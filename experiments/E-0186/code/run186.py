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
MODELS = dict(qwen='Qwen3.5-4B', granite='granite-4.0-h-1b-base', nemotron='NVIDIA-Nemotron-3-Nano-4B-BF16')
ROWS = ['R0', 'EX', 'F', 'X', 'R', 'Xw', 'V', 'Xa']
N0, W = 1024, 256
TEMP, TOPP = 0.6, 0.95
DEV = 'cuda'


def load(key, dev='cuda', dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = os.path.join(ROOT, MODELS[key])
    tok = AutoTokenizer.from_pretrained(path)
    if key == 'qwen':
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


def fwd(model, ids, cache, B=1):
    t = torch.tensor([[ids]] * B, device=DEV) if isinstance(ids, int) else ids
    o = model(input_ids=t, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return o.logits[:, -1].float(), (getattr(o, 'past_key_values', None) or getattr(o, 'cache', None))


def kl_rows(lg, iex):
    lp = torch.log_softmax(lg.double(), -1); ex = lp[iex]
    return (ex.exp()[None] * (ex[None] - lp)).sum(-1)


@torch.inference_mode()
def run_history(model, hk, h, bits, n0=N0, Wn=W, parity=False, seed=0, rows=ROWS):
    hk.bits = bits; hk.seed = seed; hk.rec = {}; hk.rec_on = False
    prompt = torch.tensor([h['prompt_ids']], device=DEV); g = h['gen_ids']
    assert len(g) >= n0 + Wn + HK.HOR, len(g)
    T = {}; t0 = time.time()
    hk.mode = 'off'
    _, cache = fwd(model, prompt, None)
    HK.quantise_cache(cache, hk, bits)
    hk.mode = 'prefix'
    say('prefill done', prompt.shape[1])
    for i in range(n0):
        hk.n = i; hk.rec_on = i >= n0 - HK.RING
        fwd(model, g[i], cache)
        if i % 256 == 0: say('prefix', i)
    T['prefix'] = time.time() - t0; t0 = time.time()
    snap = copy.deepcopy(cache); res = dict(iid=h['iid'], idx=h['idx'], bits=bits, n0=n0, W=Wn, rows=list(rows), r=hk.r, Kr=hk.Kr, H=hk.H, NL=hk.NL)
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
    for i in range(n0, n0 + Wn + HK.HOR):
        hk.n = i; lg, _ = fwd(model, g[i], c)
        if i <= n0 + Wn: L0.append(lg)
    hk.rec_on = False; del c
    T['record'] = time.time() - t0; t0 = time.time(); say('record done', T)
    # arms pass
    B = len(rows); c = snap; c.reorder_cache(torch.zeros(B, dtype=torch.long, device=DEV))
    hk.set_mode('arms', list(rows)); hk.n0 = n0; hk.W = Wn; iex = rows.index('EX'); KL = []; flips = []; LR0 = []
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
    res['time'] = T; res['steps_per_s_arms'] = (Wn + 1) / T['arms']
    hk.rec = {}; hk.D = {}; hk.B = None
    return res


def arms(a):
    model, tok = load(a.model)
    hk = HK.install(model, 'cuda', a.bits)
    H = [json.loads(l) for l in open(a.hist)]; H = [h for h in H if h['usable']]
    if a.idx: H = [H[int(i)] for i in a.idx.split(',')]
    done = set()
    if os.path.exists(a.out): done = {(json.loads(l)['iid'], json.loads(l)['bits']) for l in open(a.out)}
    for k, h in enumerate(H):
        if (h['iid'], a.bits) in done: continue
        t0 = time.time()
        res = run_history(model, hk, h, a.bits, parity=a.parity or k == 0, seed=h['idx'], rows=a.rows.split(','))
        res['model'] = a.model; res['wall'] = time.time() - t0
        open(a.out, 'a').write(json.dumps(res) + '\n')
        print(f"[arms] {a.model} b{a.bits} {h['iid']} {res['wall']:.0f}s {res['time']} kl {dict((k_, round(v, 5)) for k_, v in res['kl_mean'].items())} parity {res.get('parity')}", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode'); p.add_argument('--model', required=True); p.add_argument('--prompts'); p.add_argument('--hist')
    p.add_argument('--out', required=True); p.add_argument('--n', type=int, default=64); p.add_argument('--bs', type=int, default=8)
    p.add_argument('--bits', type=int, default=4); p.add_argument('--idx', default=''); p.add_argument('--parity', action='store_true'); p.add_argument('--rows', default=','.join(ROWS))
    a = p.parse_args()
    if a.mode == 'gen':
        open(a.out, 'a').close(); gen(a)
    else: arms(a)
