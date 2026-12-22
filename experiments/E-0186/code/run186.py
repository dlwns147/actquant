"""E-0186 driver.
  run186.py gen   --model KEY --prompts math.json --out hist.jsonl [--n N] [--bs 8]          FP (bf16, native HF) sampled histories
  run186.py arms  --model KEY --hist hist.jsonl --out res.jsonl --bits 4 [--idx 0,1,..] [--parity]   prefix / record / arms per history
Models (container paths, env E186_MODELS overrides the root): qwen = Qwen3.5-4B (GDN), granite = granite-4.0-h-1b-base, nemotron =
NVIDIA-Nemotron-3-Nano-4B-BF16 (both Mamba-2 hybrids). Step i feeds gen[i] (after a native chunked prefill of the prompt, whose final
recurrent state is quantised once); window writes i = n0 .. n0+W-1; KL(EX || row) over the logits of steps n0+1 .. n0+W."""
import os, sys, json, time, copy, argparse
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h186 as HK
torch.set_num_threads(int(os.environ.get('E186_THREADS', '8')))
PROG = os.environ.get('E186_PROG', '1') == '1'


def say(*a):
    if PROG: print('[prog]', time.strftime('%H:%M:%S'), *a, flush=True)

ROOT = os.environ.get('E186_MODELS', '/models')
MODELS = dict(qwen='Qwen3.5-4B', granite='granite-4.0-h-1b-base', nemotron='NVIDIA-Nemotron-3-Nano-4B-BF16',
              qwen9='Qwen3.5-9B', nemotron9='NVIDIA-Nemotron-Nano-9B-v2')     # 9B addendum (user 12-22): GDN / Mamba-2 hybrids
ROWS = ['R0', 'EX', 'F', 'X', 'R', 'Xw', 'V', 'Xa']
N0, W = 1024, 256
TEMP, TOPP = 0.6, 0.95
DEV = 'cuda'


def load(key, dev='cuda', dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = os.path.join(ROOT, MODELS[key])
    tok = AutoTokenizer.from_pretrained(path)
    if key.startswith('qwen'):
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(path, dtype=dtype, device_map=dev, use_kernels=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, device_map=dev, use_kernels=False)
    model.eval(); [p.requires_grad_(False) for p in model.parameters()]
    return model, tok


def prompt_text(key, tok, user):
    if key == 'granite': return f'Question: {user}\nAnswer: Let us think step by step.\n'
    return tok.apply_chat_template([dict(role='user', content=user)], add_generation_prompt=True, tokenize=False)


def eos_ids(model, tok):
    e = model.generation_config.eos_token_id
    e = set(e if isinstance(e, (list, tuple)) else [e]) if e is not None else set()
    if tok.eos_token_id is not None: e.add(tok.eos_token_id)
    return sorted(x for x in e if x is not None)


@torch.inference_mode()
def gen(a):
    model, tok = load(a.model)
    items = json.load(open(a.prompts))[:a.n]
    tok.padding_side = 'left'
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    need = N0 + W + HK.HOR; eos = eos_ids(model, tok); out = open(a.out, 'a')
    done = {json.loads(l)['iid'] for l in open(a.out)} if os.path.getsize(a.out) else set()
    items = [x for x in items if x['id'] not in done]
    for b0 in range(0, len(items), a.bs):
        bt = items[b0:b0 + a.bs]; t0 = time.time()
        texts = [prompt_text(a.model, tok, x['user']) for x in bt]
        enc = tok(texts, return_tensors='pt', padding=True, add_special_tokens=(a.model == 'granite')).to('cuda')
        torch.manual_seed(186000 + bt[0]['idx'])
        o = model.generate(**enc, do_sample=True, temperature=TEMP, top_p=TOPP, top_k=0, max_new_tokens=need, pad_token_id=tok.pad_token_id)
        P = enc['input_ids'].shape[1]
        for r, x in enumerate(bt):
            pid = enc['input_ids'][r][enc['attention_mask'][r].bool()].tolist(); g = o[r, P:].tolist()
            cut = next((i for i, t in enumerate(g) if t in eos), None)
            row = dict(iid=x['id'], idx=x['idx'], model=a.model, prompt_ids=pid, gen_ids=g if cut is None else g[:cut + 1], eos_at=cut,
                       usable=cut is None and len(g) >= need, T=TEMP, top_p=TOPP, seed=186000 + bt[0]['idx'])
            out.write(json.dumps(row) + '\n'); out.flush()
        print(f'[gen] {a.model} batch {b0} {time.time() - t0:.0f}s usable {sum(1 for r in range(len(bt)) if True)}', flush=True)


def turn_insert(tok, user, eos_tok):
    """token ids that close the finished assistant turn (if the generated EOS did not already) and open a new user turn + the generation
    prompt, rendered by the model's own chat template: suffix of render([u:A, a:BXB, u:CXC]) after the assistant content"""
    P2 = tok.apply_chat_template([dict(role='user', content='AXA'), dict(role='assistant', content='BXB'), dict(role='user', content='CXC')],
                                 add_generation_prompt=True, tokenize=False)
    suf = P2[P2.index('BXB') + 3:].replace('CXC', user)
    e = tok.decode([eos_tok]) if eos_tok is not None else ''
    j = len(suf) - len(suf.lstrip())       # nemotron9's template closes a turn with '\n<SPECIAL_12>\n' (qwen / nemotron 4B: j = 0, unchanged)
    if e and suf[j:].startswith(e): suf = suf[j + len(e):]
    return tok(suf, add_special_tokens=False)['input_ids']


@torch.inference_mode()
def gen_mt(a):
    """multi-turn histories (coordinator 12-21, option i): conversation k starts with prompt k; after each answer (EOS) the next prompt
    k + NC*j is appended as a new user turn (unchanged chat template; earlier thinking stays in context: the token stream is concatenated,
    never re-rendered) and generation continues, until t_b (first ASSISTANT token at generated index >= 1024) + W + HOR tokens exist."""
    model, tok = load(a.model); items = json.load(open(a.prompts)); NC = a.n
    tok.padding_side = 'left'
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    eos = eos_ids(model, tok); out = open(a.out, 'a')
    C = [dict(k=k, turn=0, pid=tok(prompt_text(a.model, tok, items[k]['user']), add_special_tokens=False)['input_ids'], gen=[], mask=[], turns=[items[k]['id']]) for k in range(NC)]
    def tb(c):
        return next((i for i in range(N0, len(c['gen'])) if c['mask'][i]), None)
    def done(c):
        t = tb(c); return t is not None and len(c['gen']) >= t + W + HK.HOR
    rnd = 0
    while True:
        live = [c for c in C if not done(c)]
        if not live: break
        for b0 in range(0, len(live), a.bs):
            bt = live[b0:b0 + a.bs]; t0 = time.time()
            seqs = [c['pid'] + c['gen'] for c in bt]; L = max(map(len, seqs)); pad = tok.pad_token_id
            ids = torch.tensor([[pad] * (L - len(x)) + x for x in seqs], device=DEV); am = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in seqs], device=DEV)
            need = max(max(tb(c) or len(c['gen']), N0) + W + HK.HOR + 64 - len(c['gen']) for c in bt)
            torch.manual_seed(186000 + 7919 * rnd + bt[0]['k'])
            o = model.generate(input_ids=ids, attention_mask=am, do_sample=True, temperature=TEMP, top_p=TOPP, top_k=0, max_new_tokens=max(need, 16), pad_token_id=pad)
            for r, c in enumerate(bt):
                g = o[r, L:].tolist(); cut = next((i for i, t in enumerate(g) if t in eos), None)
                g = g if cut is None else g[:cut + 1]
                c['gen'] += g; c['mask'] += [1] * len(g)
                if cut is not None and not done(c):
                    c['turn'] += 1; j = c['k'] + NC * c['turn']; it = items[j % len(items)]; c['turns'].append(it['id'])
                    ins = turn_insert(tok, it['user'], g[-1]); c['gen'] += ins; c['mask'] += [0] * len(ins)
            print(f'[gen_mt] {a.model} round {rnd} batch {b0} {time.time() - t0:.0f}s lens {[len(c["gen"]) for c in bt]}', flush=True)
        rnd += 1
        assert rnd < 12, 'too many rounds'
    for c in C:
        t = tb(c)
        out.write(json.dumps(dict(iid=items[c['k']]['id'] + '|mt', idx=items[c['k']]['idx'], model=a.model, prompt_ids=c['pid'], gen_ids=c['gen'], asst_mask=c['mask'],
                                  turns=c['turns'], t_b=t, t_b_moved=t != N0, usable=True, T=TEMP, top_p=TOPP, multi_turn=True)) + '\n')
    out.flush()


def fwd(model, ids, cache, B=1):
    t = torch.tensor([[ids]] * B, device=DEV) if isinstance(ids, int) else ids
    o = model(input_ids=t, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return o.logits[:, -1].float(), (getattr(o, 'past_key_values', None) or getattr(o, 'cache', None))


def kl_rows(lg, iex):
    lp = torch.log_softmax(lg.double(), -1); ex = lp[iex]
    return (ex.exp()[None] * (ex[None] - lp)).sum(-1)


@torch.inference_mode()
def run_history(model, hk, h, bits, n0=N0, Wn=W, parity=False, seed=0, rows=ROWS, prefix_bits=None, accum=False):
    pb = bits if prefix_bits is None else prefix_bits
    hk.bits = pb; hk.seed = seed; hk.rec = {}; hk.rec_on = False
    prompt = torch.tensor([h['prompt_ids']], device=DEV); g = h['gen_ids']
    assert len(g) >= n0 + Wn + HK.HOR, len(g)
    T = {}; t0 = time.time()
    hk.mode = 'off'
    _, cache = fwd(model, prompt, None)
    HK.quantise_cache(cache, hk, pb)
    hk.mode = 'prefix'
    say('prefill done', prompt.shape[1])
    for i in range(n0):
        hk.n = i; hk.rec_on = i >= n0 - HK.RING
        fwd(model, g[i], cache)
        if i % 256 == 0: say('prefix', i)
    T['prefix'] = time.time() - t0; t0 = time.time()
    hk.bits = bits
    snap = copy.deepcopy(cache); res = dict(prefix_bits=pb, iid=h['iid'], idx=h['idx'], bits=bits, n0=n0, W=Wn, rows=list(rows), r=hk.r, Kr=hk.Kr, H=hk.H, NL=hk.NL)
    if parity:      # hook-off == native HF (bitwise), 8 steps from the same state
        P = {}
        for m in ('native', 'off'):
            c = copy.deepcopy(snap); hk.mode = m; hk.rec_on = False; L = []
            for i in range(n0, n0 + 8): hk.n = i; L.append(fwd(model, g[i], c)[0])
            P[m] = torch.cat(L)
        res['parity'] = dict(bitwise=bool(torch.equal(P['native'], P['off'])), maxabs=float((P['native'] - P['off']).abs().max()))
        del c
    # record pass (R0, batch 1): reads of steps n0 .. n0+Wn+HOR-1
    c = copy.deepcopy(snap); hk.mode = 'record'; hk.rec_on = True; L0 = []
    if hk.hx is not None: hk.hx.st = {}
    for i in range(n0, n0 + Wn + HK.HOR):
        hk.n = i; lg, _ = fwd(model, g[i], c)
        if i <= n0 + Wn: L0.append(lg)
    hk.rec_on = False; del c
    T['record'] = time.time() - t0; t0 = time.time(); say('record done', T)
    # arms pass
    B = len(rows); c = snap; c.reorder_cache(torch.zeros(B, dtype=torch.long, device=DEV))
    if hk.hx is not None: hk.hx.st = {}
    hk.set_mode('arms', list(rows)); hk.n0 = n0; hk.W = Wn; hk.accum = None
    if accum:       # addendum C: accumulated read error on the frozen R0 trajectory (accum186)
        import accum186; assert hk.arch == 'gdn' and not hk.probe and HK.FRAC, '--accum: GDN, no probe, --frac_match'
        hk.accum = accum186.Accum(hk.NL, hk.H, hk.Kr, hk.Vd, rows, DEV, n0, seed=seed)
    iex = rows.index('EX'); KL = []; flips = []; LR0 = []
    for i in range(n0, n0 + Wn + 1):
        ta = time.time(); hk.n = i; hk.begin_step(); tb = time.time(); lg, _ = fwd(model, g[i], c, B)
        if i - n0 in (0, 1, 2, 16, 64, 128): torch.cuda.synchronize() if DEV == 'cuda' else None; say('arms step', i - n0, f'bases {tb - ta:.2f}s fwd {time.time() - tb:.2f}s')
        if i > n0:
            KL.append(kl_rows(lg, iex)); flips.append((lg.argmax(-1) != lg[iex].argmax()).float())
        LR0.append(lg[rows.index('R0')])
    T['arms'] = time.time() - t0
    KL = torch.stack(KL, 1); FL = torch.stack(flips, 1)
    res['kl'] = KL.cpu().tolist(); res['flip'] = FL.mean(1).cpu().tolist()
    res['kl_mean'] = dict(zip(rows, KL.mean(1).cpu().tolist()))
    res['r0_batch_vs_record_maxabs'] = float((torch.stack(LR0) - torch.cat(L0)).abs().max())
    res['stats'] = {k: v.cpu().tolist() for k, v in hk.stats.items()}; res['stat_keys'] = HK.STAT_KEYS
    res['expA'] = hk.expA.cpu().tolist(); res['expA_keys'] = HK.EXPA_KEYS
    res['unc'] = hk.unc.cpu().tolist(); res['unc_keys'] = HK.UNC_KEYS
    if hk.probe: res['probe'] = hk.pst.cpu().tolist(); res['probe_keys'] = HK.PROBE_KEYS; res['ser'] = [hk.ser[t] for t in sorted(hk.ser)]
    if hk.accum is not None: res['accum'] = hk.accum.result(); hk.accum = None
    res['time'] = T; res['steps_per_s_arms'] = (Wn + 1) / T['arms']
    hk.rec = {}; hk.D = {}; hk.B = None
    return res


def arms(a):
    model, tok = load(a.model)
    hk = HK.install(model, 'cuda', a.bits); hk.probe = os.environ.get('E186_PROBE', '0') == '1'
    if a.frac_match: HK.FRAC = True
    if a.codec == 'hx':      # addendum B: E-0185 deployed codec, uniform width a.bits, w = 1 (codec186)
        import codec186; assert hk.arch == 'gdn' and a.prefix_bits == 0 and not a.sweep; hk.codec = 'hx'; hk.hx = codec186.HX(hk.H, hk.Kr, hk.Vd, a.bits, 'cuda')
    H = [json.loads(l) for l in open(a.hist)]; H = [h for h in H if h['usable']]
    if a.idx: H = [H[int(i)] for i in a.idx.split(',')]
    done = set()
    if os.path.exists(a.out): done = {(json.loads(l)['iid'], json.loads(l)['bits']) for l in open(a.out)}
    for k, h in enumerate(H):
        if (h['iid'], a.bits) in done: continue
        t0 = time.time()
        for bits in [int(x) for x in a.sweep.split(',')] if a.sweep else [a.bits]:
          for pbits in ([bits] if a.prefix_bits < 0 else [a.prefix_bits]):
            res = run_history(model, hk, h, bits, n0=h.get('t_b') or N0, Wn=a.W, parity=a.parity or k == 0, seed=h['idx'], rows=a.rows.split(','), prefix_bits=pbits, accum=a.accum)
            res['model'] = a.model; res['wall'] = 0.0; res["codec"] = a.codec; res["frac_match"] = a.frac_match
            if a.sweep: open(a.out, 'a').write(json.dumps(res) + '\n'); print(f"[sweep] {a.model} b{bits} prefix{pbits} kl {res['kl_mean']} rel_e2 {sum(x[0] for x in res.get('ser', [[0, 1]])) / max(sum(x[1] for x in res.get('ser', [[0, 1]])), 1e-30):.3e}", flush=True)
        if a.sweep: continue
        if 'asst_mask' in h: res['asst_frac_window'] = sum(h['asst_mask'][res['n0']:res['n0'] + W]) / W; res['t_b_moved'] = h.get('t_b_moved')
        res['model'] = a.model; res['wall'] = time.time() - t0; res["codec"] = a.codec; res["frac_match"] = a.frac_match
        if DEV == 'cuda': res['peak_mem_gb'] = torch.cuda.max_memory_allocated() / 1e9
        open(a.out, 'a').write(json.dumps(res) + '\n')
        print(f"[arms] {a.model} b{a.bits} {h['iid']} {res['wall']:.0f}s {res['time']} kl {dict((k_, round(v, 5)) for k_, v in res['kl_mean'].items())} parity {res.get('parity')} peak_mem_gb {res.get('peak_mem_gb')}", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode'); p.add_argument('--model', required=True); p.add_argument('--prompts'); p.add_argument('--hist')
    p.add_argument('--out', required=True); p.add_argument('--n', type=int, default=64); p.add_argument('--bs', type=int, default=8)
    p.add_argument('--bits', type=int, default=4); p.add_argument('--idx', default=''); p.add_argument('--parity', action='store_true'); p.add_argument('--rows', default=','.join(ROWS)); p.add_argument('--W', type=int, default=W); p.add_argument('--sweep', default=''); p.add_argument('--prefix_bits', type=int, default=-1); p.add_argument('--codec', default='rtn', choices=['rtn', 'hx']); p.add_argument('--frac_match', action='store_true'); p.add_argument('--accum', action='store_true')
    a = p.parse_args()
    if a.mode == 'gen':
        open(a.out, 'a').close(); gen(a)
    elif a.mode == 'gen_mt':
        open(a.out, 'a').close(); gen_mt(a)
    else: arms(a)
