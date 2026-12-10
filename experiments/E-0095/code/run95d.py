"""E-0095 dense runner (Qwen3-4B / Qwen3-1.7B): engine95 (engine93 fp mode) with weights from the E-0095 builds; same items, prompt suffix,
chat template, per-item seeded sampler (sampler.py), scorer (score66 with the Qwen3 special ids) and row format as gsm95.py.
  python code/run95d.py --arm awqonly --runs nothink:greedy:1024,think:sample:16384 [--first 8] --out <dir>      (env MK, MPATH set by lane.sh)"""
import argparse, json, os, time
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True, choices=['bf16', 'awqonly', 'awqclipstd']); ap.add_argument('--runs', required=True)
ap.add_argument('--bs', type=int, default=24); ap.add_argument('--first', type=int, default=None); ap.add_argument('--smoke', action='store_true')
ap.add_argument('--max_new_override', type=int, default=None); ap.add_argument('--out', required=True); a = ap.parse_args()
import scorer as S
S.THINK_END, S.IM_END, S.EOT = 151668, 151645, 151643; S.STOP = (S.IM_END,)      # Qwen3 ids (scorer.py holds Qwen3.5's)
import score66, items68
from sampler import SEED_BASE, TEMP, TOPK, TOPP, MINP, reference_warpers, inverse_cdf
import engine95 as E
from transformers import AutoModelForCausalLM, AutoTokenizer
MK, MPATH = os.environ['MK'], os.environ['MPATH']; SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
split, ids = items68.ids(smoke=a.smoke); probs = items68.load(split, ids)
if a.first: probs = probs[:a.first]
os.makedirs(a.out, exist_ok=True); t00 = time.time()
tok = AutoTokenizer.from_pretrained(MPATH)
assert tok.pad_token_id == S.EOT and tok.eos_token_id == S.IM_END and tok.convert_tokens_to_ids('</think>') == S.THINK_END
model = AutoModelForCausalLM.from_pretrained(MPATH, dtype=torch.bfloat16, device_map='cuda', attn_implementation='sdpa').eval()
for p in model.parameters(): p.requires_grad_(False)
winfo = dict(key='bf16', n_linears=0)
if a.arm != 'bf16':
    from safetensors.torch import load_file
    path = f"{os.environ['QROOT']}/{MK}/w4-{a.arm}/w4.safetensors"; sd = load_file(path, device='cuda'); n = 0
    for k, w in sd.items():
        m = model.get_submodule(k); assert m.weight.shape == w.shape and w.dtype == torch.bfloat16, (k, m.weight.shape, w.shape, w.dtype); m.weight.data = w; n += 1
    nlin = sum(1 for nm, m in model.model.layers.named_modules() if isinstance(m, torch.nn.Linear))
    assert n == nlin, (n, nlin)
    import hashlib; winfo = dict(key=f'w4-{a.arm}', n_linears=n, path=path, sha16_first16MiB=hashlib.sha256(open(path, 'rb').read(1 << 24)).hexdigest()[:16])
eng = E.Engine(model); warp = reference_warpers(); dummy = torch.zeros(1, 1, dtype=torch.long)
dt = dict(weights_param=sorted({str(q.dtype) for q in model.parameters()}), kv_buffers='bfloat16 (engine95 alloc)', state='none (dense)', model_key=MK)
print('DTYPES', json.dumps(dt), flush=True)
dec = lambda x: tok.decode(x, skip_special_tokens=False)
for run in a.runs.split(','):
    mode, decoder, cap = run.split(':'); cap = int(cap)
    if a.max_new_override and mode == 'think': cap = a.max_new_override
    tag = f'{a.arm}_{mode}_{decoder}'; fn = os.path.join(a.out, tag + '.jsonl')
    done = {json.loads(l)['idx'] for l in open(fn) if l.strip()} if os.path.exists(fn) else set()
    todo = [(i, q, g) for i, q, g in probs if i not in done]
    items = []
    for i, q, g in todo:
        pr = tok.apply_chat_template([{'role': 'user', 'content': q + SUF}], tokenize=False, add_generation_prompt=True, enable_thinking=(mode == 'think'))
        items.append(dict(ids=tok(pr, add_special_tokens=False)['input_ids'], cap=cap, key=i, gold=g, g=torch.Generator().manual_seed(SEED_BASE + i), ent=[], marg=[], pt=[]))
    greedy = decoder == 'greedy'
    def choose(lg, it, n):
        s = lg.float()[None]; lp = torch.log_softmax(s / TEMP, -1); it['ent'].append(float(-(lp.exp() * lp).sum()))
        tv = torch.topk(s, 2, -1).values; it['marg'].append(float(tv[0, 0] - tv[0, 1]))
        if greedy:
            j = int(s.argmax(-1)[0]); it['pt'].append(float(torch.softmax(s, -1)[0, j])); return j
        pr = torch.softmax(warp(dummy.to(s.device), s), -1); u = torch.rand(1, generator=it['g'], dtype=torch.float64); j = inverse_cdf(pr, u)
        it['pt'].append(float(pr[0, j[0]])); return int(j[0])
    f = open(fn, 'a'); traces = dict(np.load(fn.replace('.jsonl', '.traces.npz'))) if os.path.exists(fn.replace('.jsonl', '.traces.npz')) else {}
    def on_done(it):
        g = it['_gen']; r = score66.score(g, it['gold'], cap, mode, dec); n = r['n_tokens']
        m, e, pt = torch.tensor(it['marg'][:n]), torch.tensor(it['ent'][:n]), torch.tensor(it['pt'][:n])
        for k, v in (('margin', m), ('ent', e), ('ptok', pt)): traces[f"{it['key']}_{k}"] = v.numpy().astype(np.float16)
        f.write(json.dumps({'arm': a.arm, 'model_key': MK, 'mode': mode, 'decoder': decoder, 'idx': it['key'], 'split': split, 'gold': it['gold'], 'max_new': cap,
            **{k: r[k] for k in ('answer', 'correct', 'ftype', 'n_tokens', 'stopped', 'think_closed', 'think_end_pos', 'n_think_end', 'hit_cap', 'eos_in_last_slot',
                                 'n_pad_in_body', 'answer_any', 'repeat_ratio', 'loop')},
            'ent_mean': float(e.float().mean()), 'top1_mean': float(pt.float().mean()), 'margin_median': float(m.float().median()), 'low_margin_frac': float((m < 0.5).float().mean()),
            'logp_tok_sum': float(torch.log(pt.double().clamp_min(1e-30)).sum()), 'ids': r['ids'], 'prompt_len': len(it['ids']), 'sec': it['sec']}) + '\n'); f.flush()
    st = {}
    if items:
        Tmax = max(len(x['ids']) for x in items) + cap + 16; torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(): st = eng.run(items, a.bs, Tmax, choose, on_done, stops=(S.IM_END,), log=lambda m: print(m, flush=True))
    f.close(); np.savez_compressed(fn.replace('.jsonl', '.traces.npz'), **traces)
    rows = [json.loads(l) for l in open(fn)]
    info = dict(arm=a.arm, model_key=MK, mode=mode, decoder=decoder, max_new=cap, bs=a.bs, split=split, n=len(rows), weights=winfo, dtypes=dt, runner='E-0095 engine95 (engine93 fp mode)',
                sampler=dict(temperature=TEMP, top_k=TOPK, top_p=TOPP, min_p=MINP, seed=f'{SEED_BASE} + item idx') if decoder == 'sample' else 'greedy argmax', run_stats=st,
                peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, acc=sum(r['correct'] for r in rows) / max(1, len(rows)), cap_rate=sum(r['hit_cap'] for r in rows) / max(1, len(rows)),
                gen_tokens=sum(r['n_tokens'] for r in rows), setup_s=time.time() - t00)
    json.dump(info, open(fn.replace('.jsonl', '.info.json'), 'w')); print(json.dumps({k: v for k, v in info.items() if k not in ('weights', 'dtypes')}, default=str), flush=True)
