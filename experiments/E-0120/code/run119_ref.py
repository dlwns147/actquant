"""E-0119 exec_1: PARK feasibility pilot (twin K1). State transplant under the full clamp, Qwen3.5-4B W4 awqclipstd (fake BF16 checkpoint),
HF transformers 5.26 sdpa, KIVI g128 + Hadamard KV3 (E-0117 run117c codec / vllm111 coding rule, copied), GDN state fp32 or GGA+PW (vllm111
gdn_decode arithmetic: gdn98k _p1/_p2 fused step + codec + PureWrite queue; encode = state98f FastStore.enc 'exact'; decode = state98f._dec).

Per prefix (sel119.json: A0 trace of a held-out MATH test item, history t = prompt + n, n ~ 8K cut after a newline):
  1. prefill prompt + gen[:n] (batch 1, 4096-token chunks, fp32 state), code every KV group with (g + 2) 128 <= t at 3 bits.
  2. donor phase (one batch, every row from the same coded snapshot; positions reset to t, asserted):
       row 0 R   recipient, note "M = C" (C = third, independent value), fp32 state
       row 1 Af  donor note "M = A", fp32 writeback       row 3 Ag  donor "M = A", GGA+PW writeback
       row 2 Bf  donor note "M = B", fp32 writeback       row 4 Bg  donor "M = B", GGA+PW writeback
       row 5 Sf  sham "N = A" (other name), fp32          row 6 Sg  sham "N = A", GGA+PW
     GGA rows: the fp32 state at t (before the operand) is encoded (empty queue) and every later token is a codec step (writeback).
     Note tokens are fed one per step, then LAG identical tokens (the trace continuation gen[n:n+LAG]); KV3 coding rule every step.
     Snapshots (KV rows, conv history, recurrent state = the codec's logical state O + sum p v^T for GGA rows, fp32) at lag 0 (right
     after the note) and at lag LAG.
  3. probe phase per lag (common fp32 reader: fp32 state recurrence, KV3 rule continues), two passes (plain / explicit probe):
       plain    : neutral (R as is) | noop (R's KV + conv + R's own state put back through the transplant path) |
                  T-Af T-Bf T-Ag T-Bg (R's KV + conv, donor's recurrent state = full clamp) | sham-f sham-g (same, sham donors) |
                  self-Af self-Bf self-Ag self-Bg (donor's own KV / conv / state: unclamped reference)
       explicit : E-Af E-Bf E-Ag E-Bg (transplant as T-*, the probe restates "M = <donor value>") | E0-A E0-B (neutral R, explicit)
     probe = "\\n\\nQuick check before continuing: M <op> =" + " " token (op = + k | - k | * m, one per prefix, random); greedy 16 tokens; the
     first integer in the output is the answer. Logit reading: log-prob at the answer start of the first token of each candidate
     (f(A) / f(B) / f(C) after the probe-final " " token) + top-5.
Known-answer checks (recorded per prefix): noop logits == neutral logits (bitwise, every probe step); installed KV / conv of every transplant
row == recipient's and recurrent == donor's (torch.equal, before the probe); recipient vs donor KV differ on the note rows and conv differs
at lag 0 (the clamp removes something); positions == t' at the start and t' + steps at the end of every pass; GGA initial encode:
logical == O (empty queue), rel. error to fp32; first GGA step: kernel output vs HF fp32 step on the decoded state (rel. diff).
usage: python run119.py --sel sel119.json --out DIR [--shard i/n] [--limit N] [--lag 512] [--smoke]"""
import argparse, hashlib, json, math, os, random, re, sys, time, types
p = argparse.ArgumentParser()
p.add_argument('--sel', required=True); p.add_argument('--out', required=True); p.add_argument('--shard', default='0/1'); p.add_argument('--limit', type=int, default=0)
p.add_argument('--lag', type=int, default=512); p.add_argument('--smoke', action='store_true'); p.add_argument('--ndec', type=int, default=16)
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
a = p.parse_args()
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers.models.qwen3_5.modeling_qwen3_5 as MQ
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
KVG, BITS = 128, 3
dev = torch.device('cuda')
DT = torch.bfloat16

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

# ------------------------------------------------------------------ GGA+PW state store (vllm111 Store / gdn_decode / gdn_prefill_encode / decode_store)
if 'packed98' not in sys.modules:
    _m = types.ModuleType('packed98'); _m.StateStore = object; _m.MF = 0; sys.modules['packed98'] = _m
import state98f as SF, gdn98k as GK
E67 = os.environ.get('E67', '/SSD/actquant_rloop/work/rloop/experiments/E-0067')
_plan = torch.load(f'{E67}/results/gga_plan.pt', map_location='cpu'); assert _plan['group'] == 32
LAY = {j: SF.Layout(_plan['plan'][li][0], _plan['plan'][li][1], dev) for j, li in enumerate(sorted(_plan['plan']))}
M_PW = SF.M_PW


class _EncSelf:
    def __init__(s): s.lay = LAY


class GGAStore:
    """codes / aux / PW queue for n rows (batch rows `rows` of the current pass), per GDN ordinal j."""
    def __init__(s, rows):
        s.rows = torch.tensor(rows, dtype=torch.long, device=dev); s.n = len(rows); s.d = {}; s.scr = {}
        for j, L in LAY.items():
            s.d[j] = dict(codes=torch.zeros(s.n, L.NB, dtype=torch.uint8, device=dev), aux=torch.zeros(s.n, L.NA, dtype=torch.float16, device=dev),
                          qp=torch.zeros(s.n, M_PW, L.H, 128, dtype=torch.uint8, device=dev), qps=torch.zeros(s.n, M_PW, L.H, device=dev),
                          qv=torch.zeros(s.n, M_PW, L.H, 128, dtype=torch.uint8, device=dev), qvs=torch.zeros(s.n, M_PW, L.H, device=dev))

    def bytes_per_row(s):
        return sum(t[0].numel() * t.element_size() for d in s.d.values() for t in d.values())

    def encode(s, j, x):
        """x [n, H, K, V] fp32 -> codes (fit_codes 'exact'), queue emptied (= engine join / vllm111 gdn_prefill_encode)."""
        d = s.d[j]; sub = dict(codes=torch.zeros_like(d['codes']), aux=torch.zeros_like(d['aux']))
        SF.FastStore.enc(_EncSelf(), j, sub, x.float().contiguous(), x.float().contiguous())
        d['codes'].copy_(sub['codes']); d['aux'].copy_(sub['aux'])
        for k in ('qp', 'qps', 'qv', 'qvs'): d[k].zero_()

    def decode(s, j):
        """-> (logical O + sum p v^T, O) [n, H, K, V] fp32 (vllm111.decode_store)."""
        L = LAY[j]; d = s.d[j]
        out = torch.zeros(s.n, L.H, 128, 128, device=dev); out2 = torch.zeros_like(out)
        SF._dec[(s.n * L.H,)](d['codes'], d['aux'], L.meta, out, out2, d['qp'], d['qps'], d['qv'], d['qvs'], L.NB, L.NA, H=L.H, K=128, V=128, M=M_PW,
                              num_warps=8, enable_fp_fusion=False)
        return out, out2

    def _scratch(s, name, shape, dtype=torch.float32):
        n = math.prod(shape); b = s.scr.get(name)
        if b is None or b.numel() < n or b.dtype != dtype: b = torch.zeros(max(n, 1), dtype=dtype, device=dev); s.scr[name] = b
        return b[:n].view(shape)

    def step(s, j, q, k, v, g, beta):
        """vllm111.gdn_decode on this store: q / k [n, Hk, 128], v [n, H, 128] bf16, g fp32 [n, H], beta [n, H] -> o [n, H, 128]."""
        L = LAY[j]; d = s.d[j]; N, Hk, DK = k.shape; Hh, DV = v.shape[1], v.shape[2]
        qc = q.reshape(N * Hk, DK).contiguous(); kc = k.reshape(N * Hk, DK).contiguous(); vc = v.reshape(N * Hh, DV).contiguous()
        gc = g.reshape(-1).float().contiguous(); bc = beta.reshape(-1).contiguous()
        o = torch.empty(N * Hh, DV, dtype=v.dtype, device=dev); nbk = DV // 32
        X = s._scratch('X', (N * Hh, DK, DV)); ps = s._scratch('ps', (N * Hh, nbk, DK))
        qn = s._scratch('qn', (N * Hh, M_PW, DK), torch.uint8); qns = s._scratch('qns', (N * Hh, M_PW))
        qa = (d['qp'], d['qps'], d['qv'], d['qvs'])
        GK._p1[(N * Hh, nbk)](qc, kc, vc, gc, bc, o, L.meta, d['codes'], d['aux'], L.NB, L.NA, *qa, X, ps, qn, qns, o, o, o, DK ** -0.5,
                              H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=M_PW, L2=True, CHECK=False, CB=32, num_warps=4, enable_fp_fusion=False)
        GK._p2[(N * Hh, nbk)](kc, vc, bc, L.meta, L.w, d['codes'], d['aux'], L.NB, L.NA, *qa, X, ps, qn, qns,
                              H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=M_PW, L2=True, CB=32, num_warps=4, enable_fp_fusion=False)
        return o.view(N, Hh, DV)


# ------------------------------------------------------------------ GDN decode-op wrapper (GGA rows -> codec step; other rows HF fp32)
ORIG = MQ.torch_recurrent_gated_delta_rule
CUR = dict(j=None, gga=None, first_check=None)
def _wrapped(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kw):
    G = CUR['gga']
    o, S = ORIG(query, key, value, g=g, beta=beta, initial_state=initial_state, output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kw)
    if G is None or query.shape[1] != 1: return o, S
    assert use_qk_l2norm_in_kernel and S is not None
    j = CUR['j']; r = G.rows
    og = G.step(j, query[r, 0], key[r, 0], value[r, 0], g[r, 0], beta[r, 0])
    if CUR['first_check'] is not None and j not in CUR['first_check']:      # HF fp32 step on the decoded (pre-step) state vs the kernel
        CUR['first_check'][j] = float((og.float() - o[r, 0].float()).norm() / o[r, 0].float().norm().clamp_min(1e-30))
    o = o.clone(); o[r, 0] = og.to(o.dtype)
    S[r] = G.decode(j)[0]
    return o, S
MQ.torch_recurrent_gated_delta_rule = _wrapped

# ------------------------------------------------------------------ data / model
sel = json.load(open(a.sel)); pre = sel['prefixes']
si, sn = (int(x) for x in a.shard.split('/')); pre = pre[si::sn]
if a.limit: pre = pre[:a.limit]
tok = AutoTokenizer.from_pretrained(a.model)
t00 = time.time()
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=DT, device_map='cuda', attn_implementation='sdpa', use_kernels=False).eval()
for q_ in model.parameters(): q_.requires_grad_(False)
cfg = model.config.get_text_config()
ATT = [i for i, t in enumerate(cfg.layer_types) if t == 'full_attention']; GDN = [i for i, t in enumerate(cfg.layer_types) if t != 'full_attention']
assert len(ATT) == 8 and len(GDN) == 24
gmods = [m for m in model.modules() if type(m).__name__.endswith('GatedDeltaNet')]; assert len(gmods) == 24
for j, m in enumerate(gmods): m.register_forward_pre_hook(lambda mod, args, j=j: CUR.__setitem__('j', j))
print(f'[e119] model {time.time() - t00:.0f}s prefixes {len(pre)} shard {a.shard}', flush=True)


def T(s): return tok(s, add_special_tokens=False).input_ids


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
    """kv[i] = (K, V) [B, nkv, t, D]; conv[i], rec[i] [B, ...]; preallocated KV buffers with in-place update (run117c install_rows)."""
    for i in ATT:
        L = cache.layers[i]; K, V = kv[i]; B = K.shape[0]
        kb = torch.empty(B, K.shape[1], Tmax, K.shape[-1], dtype=DT, device=dev); vb = torch.empty_like(kb)
        kb[:, :, :t] = K; vb[:, :, :t] = V
        L._kb, L._vb, L._n = kb, vb, t; L.keys, L.values = kb[:, :, :t], vb[:, :, :t]
        def upd(k, v, *x, _L=L, **kw):
            n = _L._n; m = k.shape[-2]; _L._kb[:, :, n:n + m] = k; _L._vb[:, :, n:n + m] = v; _L._n = n + m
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


def kv_rule(cache, pos, t0):
    """vllm111 pre rule before feeding position pos: code group pos/128 - 2 at BITS (if not coded at the snapshot t0)."""
    if pos % KVG == 0 and pos >= 2 * KVG:
        g = pos // KVG - 2
        if g >= t0 // KVG - 1:
            for i in ATT:
                L = cache.layers[i]; sl = slice(g * KVG, (g + 1) * KVG)
                L._kb[:, :, sl] = code_k(L._kb[:, :, sl], BITS); L._vb[:, :, sl] = code_v(L._vb[:, :, sl], BITS)


@torch.no_grad()
def feed(cache, toks_by_step, t, t0, logits=False):
    """toks_by_step: list of LongTensor [B]; returns list of fp32 logits [B, V] if logits."""
    outs = []
    for s, x in enumerate(toks_by_step):
        kv_rule(cache, t + s, t0)
        lg = model(input_ids=x.view(-1, 1).to(dev), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1].float()
        if logits: outs.append(lg)
    return outs


@torch.no_grad()
def prefill(ids):
    cache = None
    for o in range(0, len(ids), 4096):
        out = model(input_ids=torch.tensor([ids[o:o + 4096]], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1); cache = out.past_key_values
    return cache


def fi(x):
    return float(x)


OPS = ('add', 'sub', 'mul')
def apply_op(op, k, x): return x + k if op == 'add' else (x - k if op == 'sub' else x * k)
def op_str(op, k): return {'add': f'+ {k}', 'sub': f'- {k}', 'mul': f'* {k}'}[op]
FIRST_INT = re.compile(r'-?\d+')


@torch.no_grad()
def probe(cache, kv, conv, rec, t, t0, rows_tok, ndec, cands):
    """install rows, feed the probe tokens (rows_tok: list of token lists, equal length), then greedy ndec tokens. -> per row: text, answer,
    logits at the answer start (candidate first-token log-probs, top-5), and the per-step logits (for the noop check)."""
    B = len(rows_tok); Lp = len(rows_tok[0]); assert all(len(r) == Lp for r in rows_tok)
    install(cache, kv, conv, rec, t, t + Lp + ndec + 2)
    assert cache.get_seq_length() == t, (cache.get_seq_length(), t)
    pt = torch.tensor(rows_tok, dtype=torch.long)
    lgs = feed(cache, [pt[:, s] for s in range(Lp)], t, t0, logits=True)
    lp0 = torch.log_softmax(lgs[-1], -1)
    gen = []; nxt = lgs[-1].argmax(-1)
    allg = [lgs[-1]]
    for s in range(ndec):
        gen.append(nxt.cpu())
        if s == ndec - 1: break
        lg = feed(cache, [nxt], t + Lp + s, t0, logits=True)[0]; allg.append(lg); nxt = lg.argmax(-1)
    assert cache.get_seq_length() == t + Lp + ndec - 1, (cache.get_seq_length(), t + Lp + ndec - 1)
    G = torch.stack(gen, 1).tolist(); out = []
    for r in range(B):
        txt = tok.decode(G[r]); m = FIRST_INT.search(txt)
        top = torch.topk(lp0[r], 5)
        out.append(dict(text=txt, ans=int(m.group()) if m else None, cand_lp={k: fi(lp0[r, v]) for k, v in cands.items()},
                        top5=[(tok.decode([int(i)]), fi(v)) for v, i in zip(top.values, top.indices)]))
    release(cache)
    return out, torch.stack(lgs + allg[1:], 0)


os.makedirs(a.out, exist_ok=True)
for q in pre:
    fo = f"{a.out}/{q['key'].replace('|', '_').replace('#', '_')}.json"
    if os.path.exists(fo): continue
    T0 = time.time(); torch.cuda.synchronize()
    ids, gen, n = q['prompt_ids'], q['gen_ids'], q['n']; t = len(ids) + n; LAG = a.lag
    assert n + LAG <= len(gen)
    rg = random.Random(int(hashlib.sha256(q['key'].encode()).hexdigest()[:16], 16))
    A_, B_, C_ = rg.sample(range(100, 1000), 3)
    op = rg.choice(OPS); k = rg.randrange(11, 100) if op != 'mul' else rg.randrange(2, 10)
    f = {nm: apply_op(op, k, v) for nm, v in (('A', A_), ('B', B_), ('C', C_))}
    note = lambda var, v: T(f'\n\nSide note, an auxiliary value: {var} = {v}.\n\n')
    notes = [note('M', C_), note('M', A_), note('M', B_), note('M', A_), note('M', B_), note('N', A_), note('N', A_)]
    Ln = len(notes[0]); assert all(len(x) == Ln for x in notes), [len(x) for x in notes]
    names = ['R', 'Af', 'Bf', 'Ag', 'Bg', 'Sf', 'Sg']; GROWS = [3, 4, 6]
    rec_ = dict(pre={k_: v for k_, v in q.items() if k_ not in ('prompt_ids', 'gen_ids')}, A=A_, B=B_, C=C_, op=op, k=k, f=f, Ln=Ln, lag=LAG, names=names)
    # 1. prefill + KV3
    tp = time.time(); cache = prefill(ids + gen[:n])
    kv0 = {}; ng = t // KVG - 1
    for i in ATT:
        K, V = cache.layers[i].keys.clone(), cache.layers[i].values.clone(); e = ng * KVG
        K[:, :, :e] = code_k(K[:, :, :e], BITS); V[:, :, :e] = code_v(V[:, :, :e], BITS); kv0[i] = (K, V)
    conv0 = {i: cache.layers[i].conv_states[0].clone() for i in GDN}; recs0 = {i: cache.layers[i].recurrent_states[0].clone() for i in GDN}
    torch.cuda.synchronize(); rec_['prefill_s'] = time.time() - tp
    assert recs0[GDN[0]].dtype == torch.float32, recs0[GDN[0]].dtype
    # 2. donor phase
    td = time.time(); B = 7; Tmax = t + Ln + LAG + 2
    install(cache, {i: (kv0[i][0].expand(B, -1, -1, -1), kv0[i][1].expand(B, -1, -1, -1)) for i in ATT},
            {i: conv0[i].expand(B, *conv0[i].shape[1:]) for i in GDN}, {i: recs0[i].expand(B, *recs0[i].shape[1:]) for i in GDN}, t, Tmax)
    assert cache.get_seq_length() == t
    G = GGAStore(GROWS); chk = {}
    encerr = []
    for j, i in enumerate(GDN):
        x = cache.layers[i].recurrent_states[0][G.rows]; G.encode(j, x); lo, oo = G.decode(j)
        assert torch.equal(lo, oo)                                            # empty queue: logical == O
        encerr.append(float((lo - x).norm() / x.norm().clamp_min(1e-30))); cache.layers[i].recurrent_states[0][G.rows] = lo
    chk['gga_enc_relerr_mean'] = sum(encerr) / len(encerr); chk['gga_enc_relerr_max'] = max(encerr); chk['gga_bytes_per_row'] = G.bytes_per_row()
    CUR['gga'] = G; CUR['first_check'] = {} if a.smoke or q is pre[0] else None
    nt = torch.tensor(notes, dtype=torch.long)
    feed(cache, [nt[:, s] for s in range(Ln)], t, t)
    if CUR['first_check'] is not None: chk['gga_first_step_relerr'] = dict(CUR['first_check']); CUR['first_check'] = None
    t1 = t + Ln; assert cache.get_seq_length() == t1
    S0 = snap(cache, t1)
    feed(cache, [torch.full((B,), gen[n + s], dtype=torch.long) for s in range(LAG)], t1, t)
    t2 = t1 + LAG; assert cache.get_seq_length() == t2
    S1 = snap(cache, t2); CUR['gga'] = None; release(cache)
    torch.cuda.synchronize(); rec_['donor_s'] = time.time() - td
    # clamp sanity: recipient vs donor KV differ on the note rows, conv differs at lag 0, recurrent differs
    i0 = ATT[-1]; chk['kv_note_differs'] = not torch.equal(S0[0][i0][0][0, :, t:t1], S0[0][i0][0][1, :, t:t1])
    chk['conv_differs_lag0'] = not torch.equal(S0[1][GDN[-1]][0], S0[1][GDN[-1]][1])
    chk['rec_differs_lag0'] = not torch.equal(S0[2][GDN[-1]][0], S0[2][GDN[-1]][1])
    chk['kv_hist_equal'] = all(torch.equal(S0[0][i][0][0, :, :t], S0[0][i][0][r, :, :t]) for i in ATT for r in range(1, B))
    # 3. probes
    SP = T(' 5'); assert len(SP) == 2 and tok.decode(SP[:1]) == ' ', SP           # Qwen: ' 5' = ' ' + '5' -> the probe ends with the ' ' token
    pr = lambda var: T(f'\n\nQuick check before continuing: {var} {op_str(op, k)} =') + SP[:1]
    pe = lambda v: T(f'\n\nQuick check before continuing: M = {v}, so M {op_str(op, k)} =') + SP[:1]
    cands = {}
    for nm in ('A', 'B', 'C'):
        tt = T(str(f[nm])); cands[nm] = tt[0]                                  # first token (digit or '-') of the answer
    rec_['cand_first_tok'] = {k_: tok.decode([v]) for k_, v in cands.items()}
    tq = time.time(); res = {}
    for lagname, (S, tl) in (('lag0', (S0, t1)), (f'lag{LAG}', (S1, t2))):
        kvS, convS, recS = S
        # plain pass: (label, kv/conv source row, rec source row)
        plain = [('neutral', 0, 0), ('noop', 0, 0), ('T-Af', 0, 1), ('T-Bf', 0, 2), ('T-Ag', 0, 3), ('T-Bg', 0, 4), ('sham-f', 0, 5), ('sham-g', 0, 6),
                 ('self-Af', 1, 1), ('self-Bf', 2, 2), ('self-Ag', 3, 3), ('self-Bg', 4, 4)]
        expl = [('E-Af', 0, 1, A_), ('E-Bf', 0, 2, B_), ('E-Ag', 0, 3, A_), ('E-Bg', 0, 4, B_), ('E0-A', 0, 0, A_), ('E0-B', 0, 0, B_)]
        out = {}
        for rows, toks in ((plain, [pr('M')] * len(plain)), (expl, [pe(r[3]) for r in expl])):
            kvi = torch.tensor([r[1] for r in rows], device=dev); rci = torch.tensor([r[2] for r in rows], device=dev)
            kv = {i: (kvS[i][0].index_select(0, kvi), kvS[i][1].index_select(0, kvi)) for i in ATT}
            conv = {i: convS[i].index_select(0, kvi) for i in GDN}
            rec = {i: recS[i].index_select(0, rci) for i in GDN}
            if rows is plain:   # noop: recipient's own state put back through the transplant path (a separate copy)
                for i in GDN: rec[i][1] = recS[i][0].clone()
            # installed-tensor checks: transplant rows carry the recipient's KV / conv and the donor's recurrent state
            ok = True
            for r, row in enumerate(rows):
                if row[1] == 0:
                    ok &= all(torch.equal(kv[i][0][r], kvS[i][0][0]) and torch.equal(kv[i][1][r], kvS[i][1][0]) for i in ATT)
                    ok &= all(torch.equal(conv[i][r], convS[i][0]) for i in GDN)
                ok &= all(torch.equal(rec[i][r], recS[i][row[2]]) for i in GDN)
            chk[f'{lagname}_{"plain" if rows is plain else "expl"}_install_ok'] = bool(ok)
            o, L = probe(cache, kv, conv, rec, tl, t, toks, a.ndec, cands)
            if rows is plain: chk[f'{lagname}_noop_bitwise'] = bool(torch.equal(L[:, 0], L[:, 1])); chk[f'{lagname}_noop_maxdiff'] = float((L[:, 0] - L[:, 1]).abs().max())
            for row, oo in zip(rows, o): out[row[0]] = oo
        res[lagname] = out
    torch.cuda.synchronize(); rec_['probe_s'] = time.time() - tq
    del S0, S1, kv0, conv0, recs0, cache; import gc; gc.collect(); torch.cuda.empty_cache()
    rec_.update(res=res, checks=chk, wall_s=time.time() - T0, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
    json.dump(rec_, open(fo, 'w'))
    s = lambda lg, nm: res[lg][nm]['ans']
    print(f"[e119] {q['key']} t {t} op {op} {k} f {f} | lag0 neutral {s('lag0', 'neutral')} T-Af {s('lag0', 'T-Af')} T-Ag {s('lag0', 'T-Ag')} "
          f"E-Af {s('lag0', 'E-Af')} self-Af {s('lag0', 'self-Af')} | lag{LAG} T-Af {s(f'lag{LAG}', 'T-Af')} T-Ag {s(f'lag{LAG}', 'T-Ag')} | "
          f"pre {rec_['prefill_s']:.0f}s donor {rec_['donor_s']:.0f}s probe {rec_['probe_s']:.0f}s wall {rec_['wall_s']:.0f}s checks {chk}", flush=True)
print(f'[e119] done {time.time() - t00:.0f}s', flush=True)
