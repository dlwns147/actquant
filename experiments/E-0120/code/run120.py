"""E-0120 exec_1: PARK check for breadth K2 — does a KV-read error written into the fp32 GDN state persist after the KV read is made common?
Qwen3.5-4B W4 awqclipstd (fake BF16 checkpoint), HF transformers 5.26 sdpa (E-0119 run119 / E-0117 run117c replay path, copied: install with
preallocated KV buffers, per-pass position reset of cumulative_length_linear, get_seq_length asserted at the start and end of every pass).
KV policy PK = E-0111 progressive KV (KIVI g128 + Hadamard-256, 16 -> 8 -> 4 -> 2 b at total length 2,816 / 4,992 / 9,728; vllm111 _kvq_prog rule:
before feeding position s (new length e = s + 1), if stage(e) > 0: stage change and s >= 256 -> every due group g < s // 128 - 1 re-quantized at the new
width from its stored values; else s % 128 == 0 and s >= 256 -> group s / 128 - 2 coded; prompt groups at stage(P) = 0). Arithmetic = vllm111
fq_reference on the rotated values (code_k / code_v of run117c); the stored values are kept un-rotated in bf16 (one extra bf16 rounding per
re-quantization vs the vLLM cache, which keeps rotated values: D-081 tolerance).

Per dev item (sel120.json; PK vLLM trace on a new MATH-train item, still reasoning at 8,192):
 0. prefill prompt + gen[:7168] (4096-token chunks; fp32 GDN state); history KV raw (bf16) and PK-coded (rule replayed s = P .. t0 - 1).
 1. window (1,024 steps, forced tokens gen[7168:8192]), one batch:
      w0 PK-read  : PK-coded history, PK rule on its rows (KV source)
      w1 BF-read  : raw history, never coded; its new K/V rows are w0's (tie: same-source new rows, read at bf16)
      w2 PK-read reinsertion (identical to w0, tied to w0)             -> known answer: w2 == w0 bitwise (state, logits)
    per step: KL(w0 || w1), KL(w0 || w2), NLL of the forced token; per-layer relative Frobenius state difference every 32 steps.
 2. carry (2,048 steps, forced gen[8192:10240]) under COMMON PK KV (= w0's KV at 8,192) and common conv (= w0's), one batch:
      c0 S_P (state of w0; KV source)      c1 S_B (state of w1; K/V rows tied to c0 -> KV stays common)
      c2 S_P reinserted (tied to c0)       c3 S_B untied (own K/V rows: secondary, the state's own write-back into KV)
    PK rule continues on all rows (incl. the 4 -> 2 b re-quantization at 9,728). Same records as the window, pairs (c0, c1/c2/c3).
 3. cross-pass floor: S_P alone (batch 1), same KV / conv / tokens; KL(c0 || floor) and state difference vs c0 per step / checkpoint
    (the same state reinserted; only the batch shape differs).
 4. (--gen, bf16 items) 4-arm generation for the (X) cost: {PK follow-up KV = w0's, BF follow-up KV = w1's} x {S_P, S_B}, common conv; one forced
    step gen[8192], then sampling (T 1, top-k 20, top-p .95; one shared uniform per step = the same random stream for all arms) to the original
    cap 16,384 generated tokens or <|im_end|>; gen_ids saved; score120.py scores (finalize87, cap -> 0). Timed apart from 2-3.
--fp32: the model runs in fp32 (KV buffers fp32; 'BF-read' = full-precision read); no generation.
usage: python run120.py --sel sel120.json --out DIR [--shard i/n] [--fp32] [--gen] [--win 1024] [--carry 2048] [--genmax 16384] [--limit N]"""
import argparse, hashlib, json, math, os, sys, time
p = argparse.ArgumentParser()
p.add_argument('--sel', required=True); p.add_argument('--out', required=True); p.add_argument('--shard', default='0/1'); p.add_argument('--limit', type=int, default=0)
p.add_argument('--fp32', action='store_true'); p.add_argument('--gen', action='store_true'); p.add_argument('--only', default='')
p.add_argument('--w0', type=int, default=7168); p.add_argument('--win', type=int, default=1024); p.add_argument('--carry', type=int, default=2048)
p.add_argument('--genmax', type=int, default=16384); p.add_argument('--every', type=int, default=32)
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
a = p.parse_args()
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
KVG = 128; TH = (2816, 4992, 9728); PKB = (16, 8, 4, 2)
dev = torch.device('cuda'); DT = torch.float32 if a.fp32 else torch.bfloat16

# ------------------------------------------------------------------ KV codec (run117c / vllm111.fq_reference, copied)
_HM = {}
def hadamard(n):
    if n not in _HM:
        h = torch.ones(1, 1, dtype=torch.float32)
        while h.shape[0] < n: h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _HM[n] = (h / math.sqrt(n)).to(device=dev, dtype=torch.float32)
    return _HM[n]
def fq_reference(x, bits, dim_tokens):
    xt = x.float().movedim(-2 if dim_tokens else -1, -1); shp = xt.shape; n = shp[-1]
    xg = xt.reshape(*shp[:-1], n // KVG, KVG); mn = xg.amin(-1, keepdim=True); mx = xg.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1; scale = ((mx - mn) / qmax).clamp_min(1e-10)
    q = torch.round((xg - mn) / scale).clamp_(0, qmax)
    return (q * scale + mn).reshape(shp).movedim(-1, -2 if dim_tokens else -1).to(x.dtype)
def rot(x): return (x.float() @ hadamard(x.shape[-1])).to(DT)
def unrot(x): return (x.float() @ hadamard(x.shape[-1]).T).to(DT)
def code_k(K, bits): return unrot(fq_reference(rot(K), bits, True))
def code_v(V, bits): return unrot(fq_reference(rot(V), bits, False))
def stage(L): return sum(L > T for T in TH)
EVENTS = dict(code=0, requant=0)


def pk_rule(Kb, Vb, s, rows):
    """vllm111 _kvq_prog decode rule before feeding position s on K/V buffers [B, nkv, T, D] (rows: list of batch rows or None = all)."""
    e = s + 1; sn = stage(e)
    if sn == 0 or s < 2 * KVG: return
    w = PKB[sn]
    if sn != stage(s): sl = slice(0, (s // KVG - 1) * KVG); EVENTS['requant'] += 1
    elif s % KVG == 0: g = s // KVG - 2; sl = slice(g * KVG, (g + 1) * KVG); EVENTS['code'] += 1
    else: return
    for Xb, f in ((Kb, code_k), (Vb, code_v)):
        if rows is None: Xb[:, :, sl] = f(Xb[:, :, sl], w)
        else:
            r = torch.tensor(rows, device=dev); Xb[r, :, sl] = f(Xb[r, :, sl], w)


# ------------------------------------------------------------------ data / model
sel = json.load(open(a.sel)); items = sel['dev']
if a.fp32: items = [x for x in items if x['fp32']]
if a.only: items = [x for x in items if x['key'] in a.only.split(',')]
si, sn_ = (int(x) for x in a.shard.split('/')); items = items[si::sn_]
if a.limit: items = items[:a.limit]
tok = AutoTokenizer.from_pretrained(a.model); IM_END = tok.convert_tokens_to_ids('<|im_end|>')
t00 = time.time()
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=DT, device_map='cuda', attn_implementation='sdpa', use_kernels=False).eval()
for q_ in model.parameters(): q_.requires_grad_(False)
cfg = model.config.get_text_config()
ATT = [i for i, t in enumerate(cfg.layer_types) if t == 'full_attention']; GDN = [i for i, t in enumerate(cfg.layer_types) if t != 'full_attention']
assert len(ATT) == 8 and len(GDN) == 24
print(f'[e120] model {time.time() - t00:.0f}s dtype {DT} items {len(items)} shard {a.shard} gen {a.gen}', flush=True)
CUR = dict(tie=None)


def release(cache):
    import gc
    for i in ATT:
        L = cache.layers[i]
        for nm in ('_kb', '_vb', 'update'):
            if nm in L.__dict__: delattr(L, nm)
        L.keys = L.values = None
    for i in GDN: cache.layers[i].conv_states[0] = cache.layers[i].recurrent_states[0] = None
    gc.collect(); torch.cuda.empty_cache()


def install(cache, kv, conv, rec, t, Tmax):
    """run119.install + tie: CUR['tie'] = [(dst, src), ...] -> the new K/V rows of dst are src's (before they are stored / attended)."""
    for i in ATT:
        L = cache.layers[i]; K, V = kv[i]; B = K.shape[0]
        kb = torch.empty(B, K.shape[1], Tmax, K.shape[-1], dtype=DT, device=dev); vb = torch.empty_like(kb)
        kb[:, :, :t] = K; vb[:, :, :t] = V
        L._kb, L._vb, L._n = kb, vb, t; L.keys, L.values = kb[:, :, :t], vb[:, :, :t]
        def upd(k, v, *x, _L=L, **kw):
            n = _L._n; m = k.shape[-2]
            if CUR['tie']:
                k = k.clone(); v = v.clone()
                for d_, s_ in CUR['tie']: k[d_] = k[s_]; v[d_] = v[s_]
            _L._kb[:, :, n:n + m] = k; _L._vb[:, :, n:n + m] = v; _L._n = n + m
            _L.keys, _L.values = _L._kb[:, :, :n + m], _L._vb[:, :, :n + m]; return _L.keys, _L.values
        L.update = upd
    for i in range(len(cache.layers)):
        if hasattr(cache.layers[i], 'cumulative_length_linear'): cache.layers[i].cumulative_length_linear = torch.tensor(t, dtype=torch.int64)
    for i in GDN:
        cache.layers[i].conv_states[0] = conv[i].contiguous().clone(); cache.layers[i].recurrent_states[0] = rec[i].float().contiguous().clone()


def snap(cache, t):
    kv = {i: (cache.layers[i]._kb[:, :, :t].clone(), cache.layers[i]._vb[:, :, :t].clone()) for i in ATT}
    conv = {i: cache.layers[i].conv_states[0].clone() for i in GDN}; rec = {i: cache.layers[i].recurrent_states[0].clone() for i in GDN}
    return kv, conv, rec


@torch.no_grad()
def prefill(ids):
    cache = None
    for o in range(0, len(ids), 4096):
        out = model(input_ids=torch.tensor([ids[o:o + 4096]], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1); cache = out.past_key_values
    return cache


@torch.no_grad()
def step(cache, x, s, pk_rows):
    """x LongTensor [B]; PK rule on pk_rows (None = all, [] = none) before feeding position s; -> fp32 log-probs [B, V]."""
    if pk_rows is None or len(pk_rows):
        for i in ATT: pk_rule(cache.layers[i]._kb, cache.layers[i]._vb, s, pk_rows)
    lg = model(input_ids=x.view(-1, 1).to(dev), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1].float()
    return torch.log_softmax(lg, -1)


def kl(lp, a_, b_): return float((lp[a_].exp() * (lp[a_] - lp[b_])).sum())
def kl_t(lpa, lpb): return float((lpa.exp() * (lpa - lpb)).sum())
def sdiff(cache, a_, b_):
    out = []
    for i in GDN:
        R = cache.layers[i].recurrent_states[0]; out.append(float((R[a_] - R[b_]).norm() / R[a_].norm().clamp_min(1e-30)))
    return out


@torch.no_grad()
def forced(cache, toks, s0, pk_rows, pairs, B, keep_lp0=False, keep_st0=False):
    """feed toks (list of ints, the same for all B rows) from position s0; per step KL for pairs, NLL of the NEXT forced token per row,
    argmax agreement; state differences every a.every steps (and after the last step). keep_lp0 / keep_st0: store row 0's log-probs / states."""
    R = dict(kl={f'{x}{y}': [] for x, y in pairs}, top1={f'{x}{y}': 0 for x, y in pairs}, nll=[[] for _ in range(B)], sd={f'{x}{y}': [] for x, y in pairs}, sd_at=[])
    LP0, ST0 = [], []
    for s, tk in enumerate(toks):
        lp = step(cache, torch.full((B,), tk, dtype=torch.long), s0 + s, pk_rows)
        for x, y in pairs:
            R['kl'][f'{x}{y}'].append(kl(lp, x, y)); R['top1'][f'{x}{y}'] += int(lp[x].argmax() == lp[y].argmax())
        if s + 1 < len(toks):
            for r in range(B): R['nll'][r].append(-float(lp[r, toks[s + 1]]))
        if keep_lp0: LP0.append(lp[0].clone())
        if (s + 1) % a.every == 0 or s + 1 == len(toks):
            R['sd_at'].append(s + 1)
            for x, y in pairs: R['sd'][f'{x}{y}'].append(sdiff(cache, x, y))
            if keep_st0: ST0.append({i: cache.layers[i].recurrent_states[0][0].clone() for i in GDN})
    return R, LP0, ST0


def sample_row(lp, u):
    """T 1, top-k 20, top-p .95 (vLLM order: top-k then top-p on the renormalized top-k), inverse CDF with uniform u."""
    v, ix = torch.topk(lp, 20); pr = torch.softmax(v, -1); c = pr.cumsum(-1)
    keep = (c - pr) < 0.95; pr = pr * keep; pr = pr / pr.sum(); c = pr.cumsum(-1)
    j = int(torch.searchsorted(c, torch.tensor([u], device=c.device, dtype=c.dtype)).clamp_max(19)); return int(ix[j])


os.makedirs(a.out, exist_ok=True)
F = None
for q in items:
    fo = f"{a.out}/{q['key'].replace('|', '_').replace('#', '_')}{'_fp32' if a.fp32 else ''}.json"
    if os.path.exists(fo): continue
    T0 = time.time(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    ids, gen = q['prompt_ids'], q['gen_ids']; P = len(ids); W0, W, C = a.w0, a.win, a.carry
    assert P < TH[0] and len(gen) >= W0 + W + C + 1, (P, len(gen))
    t0 = P + W0; t1 = t0 + W; t2 = t1 + C
    rec = dict(key=q['key'], id=q['id'], level=q['level'], P=P, t0=t0, t1=t1, t2=t2, fp32=a.fp32, stages=dict(t0=stage(t0), t1=stage(t1), t2=stage(t2)))
    chk = {}; tm = {}
    # 0. prefill + history KV (raw / PK)
    ts = time.time(); EVENTS.update(code=0, requant=0)
    cache = prefill(ids + gen[:W0])
    assert cache.get_seq_length() == t0, (cache.get_seq_length(), t0)
    kraw = {i: (cache.layers[i].keys.clone(), cache.layers[i].values.clone()) for i in ATT}
    kpk = {i: (kraw[i][0].clone(), kraw[i][1].clone()) for i in ATT}
    for s in range(P, t0):
        for i in ATT: pk_rule(kpk[i][0], kpk[i][1], s, None)
    chk['hist_events'] = dict(EVENTS)
    conv0 = {i: cache.layers[i].conv_states[0].clone() for i in GDN}; rec0 = {i: cache.layers[i].recurrent_states[0].clone() for i in GDN}
    assert rec0[GDN[0]].dtype == torch.float32
    i8 = ATT[-1]; ng = (t0 - 1) // KVG - 1
    chk['hist_pk_relerr_K_lastattn'] = float((kpk[i8][0][..., :ng * KVG, :].float() - kraw[i8][0][..., :ng * KVG, :].float()).norm() / kraw[i8][0][..., :ng * KVG, :].float().norm())
    chk['hist_tail_raw'] = bool(torch.equal(kpk[i8][0][..., ng * KVG:, :], kraw[i8][0][..., ng * KVG:, :]))
    torch.cuda.synchronize(); tm['prefill_s'] = time.time() - ts
    # 1. window
    ts = time.time(); EVENTS.update(code=0, requant=0)
    kvW = {i: (torch.cat([kpk[i][0], kraw[i][0], kpk[i][0]]), torch.cat([kpk[i][1], kraw[i][1], kpk[i][1]])) for i in ATT}
    install(cache, kvW, {i: conv0[i].expand(3, *conv0[i].shape[1:]) for i in GDN}, {i: rec0[i].expand(3, *rec0[i].shape[1:]) for i in GDN}, t0, t1 + 2)
    del kvW; assert cache.get_seq_length() == t0
    CUR['tie'] = [(1, 0), (2, 0)]
    RW, _, _ = forced(cache, gen[W0:W0 + W], t0, [0, 2], [(0, 1), (0, 2)], 3)
    CUR['tie'] = None
    assert cache.get_seq_length() == t1, (cache.get_seq_length(), t1)
    chk['win_events'] = dict(EVENTS)
    S = snap(cache, t1); release(cache)
    chk['win_w2_eq_w0'] = bool(all(torch.equal(S[2][i][2], S[2][i][0]) for i in GDN) and all(torch.equal(S[0][i][0][2], S[0][i][0][0]) for i in ATT))
    ngw = (t1 - 1) // KVG - 1
    chk['win_w1_tail_eq_w0'] = bool(all(torch.equal(S[0][i][0][1, :, ngw * KVG:], S[0][i][0][0, :, ngw * KVG:]) for i in ATT))
    chk['win_kl02_max'] = max(RW['kl']['02']); chk['win_sd02_max'] = max(max(x) for x in RW['sd']['02'])
    chk['win_conv_differs'] = bool(not all(torch.equal(S[1][i][0], S[1][i][1]) for i in GDN))
    torch.cuda.synchronize(); tm['window_s'] = time.time() - ts
    rec['window'] = RW
    SP = {i: S[2][i][0:1].clone() for i in GDN}; SB = {i: S[2][i][1:2].clone() for i in GDN}
    KP = {i: (S[0][i][0][0:1].clone(), S[0][i][1][0:1].clone()) for i in ATT}; KB = {i: (S[0][i][0][1:2].clone(), S[0][i][1][1:2].clone()) for i in ATT}
    CV = {i: S[1][i][0:1].clone() for i in GDN}
    rec['state_norm_t1'] = [float(SP[i].norm()) for i in GDN]
    del S, kraw, kpk
    # 2. carry under common PK KV
    ts = time.time(); EVENTS.update(code=0, requant=0)
    ex = lambda D, n: {i: (D[i][0].expand(n, -1, -1, -1), D[i][1].expand(n, -1, -1, -1)) if isinstance(D[i], tuple) else D[i].expand(n, *D[i].shape[1:]) for i in D}
    install(cache, ex(KP, 4), ex(CV, 4), {i: torch.cat([SP[i], SB[i], SP[i], SB[i]]) for i in GDN}, t1, t2 + 2)
    assert cache.get_seq_length() == t1
    CUR['tie'] = [(1, 0), (2, 0)]
    RC, LP0, ST0 = forced(cache, gen[W0 + W:W0 + W + C], t1, None, [(0, 1), (0, 2), (0, 3)], 4, keep_lp0=True, keep_st0=True)
    CUR['tie'] = None
    assert cache.get_seq_length() == t2, (cache.get_seq_length(), t2)
    chk['carry_events'] = dict(EVENTS)
    chk['carry_kv_common_c1'] = bool(all(torch.equal(cache.layers[i]._kb[1, :, :t2], cache.layers[i]._kb[0, :, :t2]) and torch.equal(cache.layers[i]._vb[1, :, :t2], cache.layers[i]._vb[0, :, :t2]) for i in ATT))
    chk['carry_c2_eq_c0'] = bool(all(torch.equal(cache.layers[i].recurrent_states[0][2], cache.layers[i].recurrent_states[0][0]) for i in GDN))
    chk['carry_c3_kv_differs'] = bool(not torch.equal(cache.layers[i8]._kb[3, :, t1:t2], cache.layers[i8]._kb[0, :, t1:t2]))
    chk['carry_kl02_max'] = max(RC['kl']['02'])
    release(cache); torch.cuda.synchronize(); tm['carry_s'] = time.time() - ts
    rec['carry'] = RC
    # 3. cross-pass floor (batch 1)
    ts = time.time()
    install(cache, KP, CV, SP, t1, t2 + 2); assert cache.get_seq_length() == t1
    toks = gen[W0 + W:W0 + W + C]; FL = dict(kl=[], top1=0, nll=[], sd=[], sd_at=[]); ci = 0
    for s, tk in enumerate(toks):
        lp = step(cache, torch.tensor([tk]), t1 + s, None)
        FL['kl'].append(kl_t(LP0[s], lp[0])); FL['top1'] += int(LP0[s].argmax() == lp[0].argmax())
        if s + 1 < len(toks): FL['nll'].append(-float(lp[0, toks[s + 1]]))
        if (s + 1) % a.every == 0 or s + 1 == len(toks):
            FL['sd_at'].append(s + 1)
            FL['sd'].append([float((ST0[ci][i] - cache.layers[i].recurrent_states[0][0]).norm() / ST0[ci][i].norm().clamp_min(1e-30)) for i in GDN]); ci += 1
    assert cache.get_seq_length() == t2
    release(cache); del LP0, ST0; torch.cuda.synchronize(); tm['floor_s'] = time.time() - ts
    rec['floor'] = FL
    # 4. generation (X)
    if a.gen and not a.fp32:
        ts = time.time()
        install(cache, {i: (torch.cat([KP[i][0], KP[i][0], KB[i][0], KB[i][0]]), torch.cat([KP[i][1], KP[i][1], KB[i][1], KB[i][1]])) for i in ATT}, ex(CV, 4),
                {i: torch.cat([SP[i], SB[i], SP[i], SB[i]]) for i in GDN}, t1, P + a.genmax + 2)
        assert cache.get_seq_length() == t1
        names = ['PKkv_SP', 'PKkv_SB', 'BFkv_SP', 'BFkv_SB']
        out = [list(gen[:W0 + W + 1]) for _ in range(4)]; done = [False] * 4
        rng = torch.Generator().manual_seed(int(hashlib.sha256(q['key'].encode()).hexdigest()[:15], 16))
        x = torch.full((4,), gen[W0 + W], dtype=torch.long); s = t1
        while True:
            # PK rule on rows 0, 1 only (BF follow-up rows never coded)
            lp = step(cache, x, s, [0, 1]); s += 1
            u = float(torch.rand(1, generator=rng))
            nx = []
            for r in range(4):
                if done[r]: nx.append(IM_END); continue
                tkn = sample_row(lp[r], u); out[r].append(tkn); nx.append(tkn)
                if tkn in (IM_END, tok.eos_token_id) or len(out[r]) >= a.genmax: done[r] = True
            if all(done): break
            x = torch.tensor(nx, dtype=torch.long)
        release(cache); torch.cuda.synchronize(); tm['gen_s'] = time.time() - ts; tm['gen_steps'] = s - t1
        G = {}
        for nm, g in zip(names, out):
            stop = g[-1] in (IM_END, tok.eos_token_id)
            G[nm] = dict(n_gen=len(g), hit_cap=not stop, gen_ids=g,
                         first_diverge=next((j for j in range(W0 + W + 1, min(len(g), len(out[0]))) if g[j] != out[0][j]), None))
        rec['gen'] = G
    del SP, SB, KP, KB, CV
    import gc; gc.collect(); torch.cuda.empty_cache()
    rec.update(checks=chk, timing=tm, wall_s=time.time() - T0, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, gpu=torch.cuda.get_device_name())
    json.dump(rec, open(fo, 'w'))
    m = lambda L, lo, hi: sum(L[lo:hi]) / max(len(L[lo:hi]), 1)
    print(f"[e120] {q['key']} P {P} t0 {t0} | win KL01 last512 {m(RW['kl']['01'], W - 512, W):.4f} sd01 end {sum(RW['sd']['01'][-1]) / 24:.4f} | "
          f"carry KL01 [448,512) {m(RC['kl']['01'], 448, 512):.5f} [1536,2048) {m(RC['kl']['01'], 1536, 2048):.5f} sd01 end {sum(RC['sd']['01'][-1]) / 24:.4f} | "
          f"floor KL [448,512) {m(FL['kl'], 448, 512):.5f} [1536,2048) {m(FL['kl'], 1536, 2048):.5f} sd end {sum(FL['sd'][-1]) / 24:.5f} | "
          f"gen {dict((k_, (v_['n_gen'], v_['hit_cap'], v_['first_diverge'])) for k_, v_ in rec.get('gen', {}).items())} | {tm} checks {chk}", flush=True)
print(f'[e120] done {time.time() - t00:.0f}s', flush=True)
