"""q9_exact.py (step 155 B check): the 9B engine with NOTHING approximated in state or KV cache against plain Hugging Face generation on the same BF16 checkpoint (packed W4 in the engine, its dequantised form in HF).
Engine = br184b driver (ls126, no dither: E170_DM=0), state plan U32 (every head fp32: piece and prompt-end quantisation are the identity), KV label U16 (BF16 cache) and F rows (prefill without piece quantisation, state in the exact fp32 slab, mode 0); greedy.
  hf     (plain process) 2 law prompts, greedy, 300 new tokens, chosen log p and top1 - top2 margin per step -> exact/hf.json
  eng    (through q9_run.py) per prompt one FREE greedy row and one row FORCED along the HF tokens; compares tokens, log p, and where argmax differs the margin
PASS: every argmax of the forced rows equals HF's token, or differs only where HF's margin is below 0.1."""
import json, os, sys
Q = '/SSD/actquant_rloop/E-0194/q9'; NEW = 300


def hf():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    M = os.environ['M4B']; P = [x for x in json.load(open(Q + '/specs/law.json'))['rows'] if x['meta']['arm'] == 'P'][:2]
    tok = AutoTokenizer.from_pretrained(M); model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map='cuda', attn_implementation='sdpa').eval()
    stops = [tok.convert_tokens_to_ids('<|im_end|>'), tok.eos_token_id]; out = []
    for x in P:
        ids = torch.tensor([x['prompt_ids']], device='cuda')
        r = model.generate(ids, max_new_tokens=NEW, do_sample=False, temperature=None, top_k=None, top_p=None, eos_token_id=stops, pad_token_id=tok.eos_token_id, output_logits=True, return_dict_in_generate=True)
        gen = r.sequences[0, ids.shape[1]:].tolist(); lp = []; mg = []
        for t, lg in zip(gen, r.logits):
            s = lg[0].float(); v = torch.topk(s, 2).values; lp.append(float(torch.log_softmax(s, -1)[t])); mg.append(float(v[0] - v[1]))
        out.append(dict(hid=x['group'], prompt_ids=x['prompt_ids'], gen=gen, lp=lp, margin=mg))
    os.makedirs(Q + '/exact', exist_ok=True); json.dump(out, open(Q + '/exact/hf.json', 'w')); print('[q9exact] HF done', [len(o['gen']) for o in out])


def eng():
    H = json.load(open(Q + '/exact/hf.json')); rows = []
    for i, x in enumerate(H):
        base = dict(group=x['hid'], kind='F', t_b=0, actions=[], seed=1, klref=None, meta={}, prompt_ids=x['prompt_ids'])
        rows += [dict(base, rid=f'free{i}', after='free', n_end=len(x['gen']), hist=[]), dict(base, rid=f'forced{i}', after='forced', n_end=len(x['gen']), hist=x['gen'])]
    spec, out = Q + '/exact/spec.json', Q + '/exact/engine.jsonl'; json.dump(dict(rows=rows), open(spec, 'w'))
    import br184b as B
    import torch
    B.G98.resolve = lambda *a, **k: (os.environ.get('Q9_KV', 'U16'), None, 'S2_GGA_PW', {})
    ITEMS = []

    class Greedy:
        def __init__(s, *a, **k): pass

        def __call__(s, lg, meta):
            res = [0] * len(meta); v, i = torch.topk(lg.float(), 2, dim=-1); v = v.cpu().tolist(); i = i[:, 0].cpu().tolist()
            for r, m in enumerate(meta):
                if m is None: continue
                it = m[0]
                if 'am' not in it: it['am'] = []; ITEMS.append(it)
                it['am'].append((i[r], v[r][0] - v[r][1])); res[r] = i[r]
            return res
    B.ET.Sampler = Greedy
    sys.argv = ['br184b.py', '--spec', spec, '--out', out]; B.main()
    R = {r['rid']: r for r in map(json.loads, open(out))}; am = {it['x']['rid']: it['am'] for it in ITEMS}; ok = True; res = []
    for i, x in enumerate(H):
        n = len(x['gen']); fr = R[f'free{i}']['gen']; a = [t for t, _ in am[f'forced{i}']][:n]
        dif = [k for k in range(len(a)) if a[k] != x['gen'][k]]; first = next((k for k in range(min(len(fr), n)) if fr[k] != x['gen'][k]), None)
        st = R[f'forced{i}']['st']; dlp = [abs(st[k][0] - x['lp'][k + 1]) for k in range(min(len(st), n - 1))]
        ok &= len(a) >= n - 1 and all(x['margin'][k] < 0.1 for k in dif)
        res.append(dict(hid=x['hid'], tokens=n, free_first_difference=first, free_margin_there=None if first is None else x['margin'][first], forced_argmax_differences=[(k, round(x['margin'][k], 4)) for k in dif][:20],
                        n_differences=len(dif), mean_abs_logp_diff=sum(dlp) / len(dlp), max_abs_logp_diff=max(dlp)))
    json.dump(dict(PASS=ok, kv=os.environ.get('Q9_KV', 'U16'), rows=res), open(Q + '/exact/verdict.json', 'w'), indent=1)
    print('[q9exact]', 'PASS' if ok else 'FAIL', json.dumps(res))


if __name__ == '__main__': {'hf': hf, 'eng': eng}[sys.argv[1]]()
