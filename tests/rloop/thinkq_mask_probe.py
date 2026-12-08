"""E-0037 (rloop T18, C-0124): transferred query moments vs the same document's full-prompt ThinK mask.
Qwen3-8B, s0le 5.155 weights (AWQ table), FP16 V, Hadamard KV rotation, sink 8, residual 128, final mask on.
For each gov_report TEST doc (shuffle seed 1, >= 8256 tokens): prompt = ids[:8192], scored continuation queries t = 8192..8255.
Per layer the decode cache is replayed as KIVIFakeCache builds it: the whole 8192-token prompt is masked, quantized
(K channel scheme, group 128, sink rounded up to one group kept FP), masked again; decode keys 8192..t stay FP, full dim;
V is FP16. The ThinK key-norm uses the old-key slice keys[:8064] (prompt minus residual), as in qwen3_kivi.
Mask sources: window = repo pruner (last 32 prompt queries), full = all 8192 prompt queries, transferred = mean of other
documents' continuation-query moments (calibration docs 0..n/2-1 leave-one-out; eval docs from the calibration docs).
Error = post-o_proj attention-output error vs the unquantized, unpruned K (per query), sig = reference energy.
Upstream layers run with unquantized KV (clean per-layer inputs; quantized weights).
    python3 -u tests/rloop/thinkq_mask_probe.py --n_doc 16 --out save/rloop/T18_mask_full.npz
"""
import argparse, csv, json, os, sys, time, itertools
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ap = argparse.ArgumentParser()
ap.add_argument('--name', default='Qwen3-8B'); ap.add_argument('--out', required=True)
ap.add_argument('--budget', default='5.155'); ap.add_argument('--n_doc', type=int, default=16)
ap.add_argument('--layers', type=int, nargs='+', default=None); ap.add_argument('--parity', action='store_true')
ap.add_argument('--prompt', type=int, default=8192); ap.add_argument('--n_cont', type=int, default=64)
a = ap.parse_args()
P, NC = a.prompt, a.n_cont; SEQ = P + NC; R = 128; GS = 128; SINK = 8
KB = [2, 3, 4]; PS = [16, 32, 48, 64]; SRC = ['window', 'transferred', 'full']

# ---------------- (c) planted case: runs before the model (CPU, float64) ----------------
def planted():
    g = torch.Generator().manual_seed(0); T, D, NQ = 256, 8, 64
    sk = torch.tensor([1.5, 1.2, 1.0, 3.0, 1.1, 0.9, 0.05, 1.3], dtype=torch.float64)   # ch3: big key, tiny query; ch6: tiny key, big query
    sq = torch.tensor([1.0, 1.1, 0.9, 0.02, 1.2, 1.0, 2.0, 0.8], dtype=torch.float64)
    K = torch.randn(T, D, generator=g, dtype=torch.float64) * sk; V = torch.randn(T, D, generator=g, dtype=torch.float64)
    Q = torch.randn(NQ, D, generator=g, dtype=torch.float64) * sq
    def err(keep):
        ref = (Q @ K.T / D ** .5).softmax(-1) @ V; o = (Q @ (K * keep).T / D ** .5).softmax(-1) @ V
        return float((o - ref).pow(2).sum())
    errs = {}
    for c in itertools.combinations(range(D), 2):
        keep = torch.ones(D, dtype=torch.float64); keep[list(c)] = 0; errs[c] = err(keep)
    best = min(errs, key=errs.get)
    from model.KIVICache import _think_key_pruner_query_driven as TP
    _, km = TP(K[None, None], Q[None, None], 2)  # repo scorer (it uses the last 32 of these queries)
    rep = tuple(int(i) for i in torch.nonzero(~km[0, 0]).flatten())
    score = (Q.pow(2).mean(0)) * (K.pow(2).mean(0)); mine = tuple(sorted(int(i) for i in torch.topk(score, 2, largest=False).indices))
    keyonly = tuple(sorted(int(i) for i in torch.topk(K.pow(2).mean(0), 2, largest=False).indices))
    ok = (rep == best) and (mine == best)
    print(f'[planted] best-by-enumeration {best} (err {errs[best]:.4g}; 28 masks) | repo scorer {rep} | probe scorer {mine} | key-only {keyonly} | pass {ok}', flush=True)
    return dict(planted_best=np.array(best), planted_repo=np.array(rep), planted_probe=np.array(mine), planted_keyonly=np.array(keyonly),
                planted_pass=np.array(ok), planted_errs=np.array([errs[c] for c in sorted(errs)]))
PL = planted()

from accelerate import Accelerator
from evaluator import LlamaEvaluator
import model.kv_rotation as KR
import model.KIVICache as KC
from model.KIVICache import _think_key_pruner_query_driven, KIVIFakeCache
from utils.func import process_dtype, compute_memory
from utils.data import get_tokenizer
m = a.name; pth = '/SSD/huggingface/Qwen'; T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
INPUTS = [f'save/awq_table/2611231600_{m}_{T_}_s0le/archs.csv', f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16', 'config/qwen3.json', f'{pth}/{m}']
for p_ in INPUTS: print(f'[input] {p_}: {"OK" if os.path.exists(p_) else "MISSING"}', flush=True)
assert all(os.path.exists(p_) for p_ in INPUTS), 'missing input -> outcome I'
config = json.load(open('config/qwen3.json'))[m]
KR.self_test(); KR.enable_kv_rotation(parts='kv'); acc = Accelerator()
import model.qwen3_kivi as MK
assert KC.fake_quant is KR._rotated_fake_quant, 'KV rotation not bound in model.KIVICache'
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=R, attn_sink=SINK,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
from datasets import load_dataset
tok = get_tokenizer(f'{pth}/{m}', use_fast=True); G = load_dataset('launch/gov_report', 'plain_text', split='test').shuffle(seed=1); DOCS = []
for x in G:
    ids = tok(x['document'], add_special_tokens=False)['input_ids']
    if len(ids) >= SEQ: DOCS.append(ids[:SEQ])
    if len(DOCS) >= a.n_doc: break
assert len(DOCS) == a.n_doc, f'only {len(DOCS)} docs >= {SEQ} tokens'
ND = len(DOCS); print(f'[docs] {ND} docs of {SEQ} tokens (shuffle seed 1)', flush=True)
row = [r for r in csv.DictReader(open(INPUTS[0])) if r['budget'] == a.budget]; assert len(row) == 1
arch = json.loads(row[0]['arch_json']); L = len(arch['q']['k']); LAY = a.layers if a.layers is not None else list(range(L))

# ---------------- modeled K bytes per layer (repo utils.func.compute_memory) ----------------
def kmem(bits, p):
    ar = json.loads(json.dumps(arch)); ar['q']['k'] = [[bits, GS]] * L; ar['q']['v'] = [[16, GS]] * L; ar['p'] = {'k': [p] * L, 'v': [0] * L}
    return compute_memory(ar, config, {'w': 128}, n_token=SEQ, residual_length=R, sink=SINK)
base = kmem(16, 0); kfp = SEQ * int(config['linear_shape'][config['k_linear']][0]) * 2   # one layer's FP16 K
BYTES = np.array([[(kmem(b, p) - base) / L + kfp for p in PS] for b in KB]); BYTES_P0 = np.array([(kmem(b, 0) - base) / L + kfp for b in KB])
CAP = float(BYTES_P0[KB.index(3)]); print(f'[bytes] per-layer K bytes (rows kbits {KB}, cols p {PS}):\n{BYTES}\n p0 {BYTES_P0} | cap (3-bit, p0) {CAP}', flush=True)

mod = ev.sample(arch); cfg = mod.config.kivi_config; mod.config.quant_kv_output = False; mod.config.use_cache = False
_orig_qkv = MK.quant_kv_output; MODE = {'pass': 1, 'd': 0}
MQD = np.zeros((ND, len(LAY), 8, 128), np.float32)                 # continuation-query second moments, grouped per KV head
COPY = np.zeros((ND, NC), bool)
for d, ids in enumerate(DOCS):
    big = set(zip(ids[:P - 1], ids[1:P])); COPY[d] = [(ids[t - 1], ids[t]) in big for t in range(P, SEQ)]

def gmean(q2, nkv):                                                   # (1, nh, D) -> (nkv, D), mean over the query group
    return q2.view(nkv, -1, q2.shape[-1]).mean(1)

def replay_k(K, keep, bits):
    """K: (1, nkv, SEQ, D) bf16; keep: (nkv, D) bool. Returns the decode cache keys for all SEQ positions."""
    km = keep[None, :, None, :].to(K.dtype); x = K[:, :, :P] * km
    if bits < 16:
        n = min(((SINK + GS - 1) // GS) * GS, P)
        x = torch.cat([x[:, :, :n], KC.fake_quant(x[:, :, n:].contiguous(), GS, bits, 'channel')], 2) * km
    return torch.cat([x, K[:, :, P:]], 2)

def mask_from(Mq, Mk, p):
    keep = torch.ones_like(Mq, dtype=torch.bool); idx = torch.topk(Mq * Mk, p, dim=-1, largest=False).indices
    return keep.scatter_(-1, idx, False)

def v_cache_rt(V):
    """KIVIFakeCache stores even 16-bit V through fake_quant (Hadamard-rotated, token scheme) once a token leaves the
    FP residual window; the first SINK tokens are restored to FP. Per-token op, so applying it to all positions at once
    and selecting by position (v_quant_mask) reproduces the cache."""
    x = KC.fake_quant(V.contiguous(), GS, 16, 'token').clone(); x[:, :, :SINK] = V[:, :, :SINK]; return x

def v_quant_mask(dev):
    """(NC, SEQ) 1.0 where decode query i sees the round-tripped V: positions SINK .. P-R+i (the cache moves one token
    out of the residual at each decode step before attention; KIVICache.py _update_generation)."""
    i = torch.arange(NC, device=dev)[:, None]; j = torch.arange(SEQ, device=dev)[None, :]
    return ((j >= SINK) & (j < P - R + i + 1)).float()

ERR = np.zeros((ND, len(LAY), 3, 3, 4, NC)); ERR_RAWV = np.zeros_like(ERR); ERR0 = np.zeros((ND, len(LAY), 3, NC)); SIG = np.zeros((ND, len(LAY), NC))
SAN = np.zeros((ND, len(LAY))); JAC = np.zeros((ND, len(LAY), 3, 4)); TRANS_SELF = np.array(False)
CALIB = list(range(ND // 2)) if ND >= 2 else [0]

def trans_moments(d, li):
    global TRANS_SELF
    pool = [c for c in CALIB if c != d] if d in CALIB else CALIB
    if not pool: TRANS_SELF = np.array(True); pool = [d]           # one-item run only
    return torch.tensor(MQD[pool, li].mean(0), device='cuda')

def probe(module, k, v, mask, query_states=None):
    l = module.layer_idx
    if l not in LAY: return k, v
    li = LAY.index(l); d = MODE['d']; nh, nkv = query_states.shape[1], k.shape[1]; rep = nh // nkv
    with torch.no_grad():
        if MODE['pass'] == 1:
            MQD[d, li] = gmean(query_states[:, :, P:SEQ].float().pow(2).mean(2)[0], nkv).cpu().numpy(); return k, v
        q = query_states[0, :, P:SEQ].float(); Vf = v[0].float().repeat_interleave(rep, 0)
        dV = (v_cache_rt(v) - v)[0].float().repeat_interleave(rep, 0)     # cache's 16-bit V round-trip minus raw V
        Wo = module.o_proj.weight.float(); Wo = Wo.view(Wo.shape[0], nh, -1)
        causal = torch.arange(SEQ, device=q.device)[None, :] > torch.arange(P, SEQ, device=q.device)[:, None]
        VM = v_quant_mask(q.device)
        def y(Kc, rawv=False):
            s = (q @ Kc[0].float().repeat_interleave(rep, 0).transpose(-1, -2)) * module.scaling
            A = s.masked_fill(causal, float('-inf')).softmax(-1); o_ = A @ Vf
            if not rawv: o_ = o_ + (A * VM) @ dV                             # V exactly as KIVIFakeCache serves it at each decode step
            return torch.einsum('htd,ohd->to', o_, Wo)
        yr = y(k); SIG[d, li] = yr.pow(2).sum(-1).cpu().numpy(); yr_raw = y(k, True)
        def e(Kc): return (y(Kc) - yr).pow(2).sum(-1).cpu().numpy()
        def e_raw(Kc): return (y(Kc, True) - yr_raw).pow(2).sum(-1).cpu().numpy()
        SAN[d, li] = e(replay_k(k, torch.ones(nkv, k.shape[-1], dtype=torch.bool, device=k.device), 16)).sum()
        for bi, b in enumerate(KB): ERR0[d, li, bi] = e(replay_k(k, torch.ones(nkv, k.shape[-1], dtype=torch.bool, device=k.device), b))
        old = k[:, :, :P - R]; Mk = old.float().pow(2).mean(2)[0]
        Mq = {'transferred': trans_moments(d, li), 'full': gmean(query_states[:, :, :P].float().pow(2).mean(2)[0], nkv)}
        for pi, p in enumerate(PS):
            ks = {'window': _think_key_pruner_query_driven(old, query_states[:, :, :P], p)[1][0],
                  'transferred': mask_from(Mq['transferred'], Mk, p), 'full': mask_from(Mq['full'], Mk, p)}
            for j, (s1, s2) in enumerate([('window', 'transferred'), ('window', 'full'), ('transferred', 'full')]):
                p1, p2 = ~ks[s1], ~ks[s2]; JAC[d, li, j, pi] = float((p1 & p2).sum() / (p1 | p2).sum())
            for si, s in enumerate(SRC):
                for bi, b in enumerate(KB):
                    Kx = replay_k(k, ks[s], b); ERR[d, li, si, bi, pi] = e(Kx); ERR_RAWV[d, li, si, bi, pi] = e_raw(Kx)
    return k, v

MK.quant_kv_output = probe
for MODE['pass'] in (1, 2):
    for d, ids in enumerate(DOCS):
        MODE['d'] = d; t0 = time.time()
        with torch.no_grad(): mod(torch.tensor([ids], device='cuda'), use_cache=False, logits_to_keep=1)
        if MODE['pass'] == 2:
            r = ERR[d, :, :, 0, 3].sum(-1); print(f'[pass2] doc {d}: {time.time() - t0:.0f} s | p64 k2 median err ratio full/transferred '
                  f'{np.median(r[:, 2] / r[:, 1]):.3f} window/full {np.median(r[:, 0] / r[:, 2]):.3f} | sanity max {np.max(SAN[d] / SIG[d].sum(-1)):.2e}', flush=True)
    print(f'[pass{MODE["pass"]}] done', flush=True)
MK.quant_kv_output = _orig_qkv

# ---------------- (b) parity against the real KIVIFakeCache decode ----------------
PAR = {}
if a.parity:
    ids = DOCS[0]; CAP_ = {}
    _upd = KIVIFakeCache.update
    def upd(self, ks, vs, layer_idx, cache_kwargs=None):
        out = _upd(self, ks, vs, layer_idx, cache_kwargs)
        if layer_idx == CAP_['l']:
            if ks.shape[2] > 1: CAP_['pre'] = (ks.clone(), vs.clone(), cache_kwargs['query_states'].clone(), cache_kwargs.get('key_keep_mask').clone())
            elif CAP_['step'] in (0, NC - 1): CAP_[CAP_['step']] = (ks.clone(), vs.clone(), cache_kwargs['query_states'].clone(), out[0].clone(), out[1].clone())
        return out
    KIVIFakeCache.update = upd; save = {k_: list(getattr(cfg, k_)) for k_ in ('k_bits', 'v_bits', 'k_group_size', 'v_group_size', 'k_pruning_dim', 'v_pruning_dim')}
    pb, pp = 2, 64; PAR_rows = []
    for l in LAY:
        cfg.k_bits = [16] * L; cfg.v_bits = [16] * L; cfg.k_group_size = [GS] * L; cfg.v_group_size = [GS] * L; cfg.k_pruning_dim = [0] * L; cfg.v_pruning_dim = [0] * L
        cfg.k_bits[l] = pb; cfg.k_pruning_dim[l] = pp; cfg.enable_think = True; cfg.sink = SINK; cfg.residual_length = R; cfg.packing = False
        CAP_.clear(); CAP_['l'] = l; CAP_['step'] = -1; cache = KIVIFakeCache(cfg)
        with torch.no_grad():
            mod(torch.tensor([ids[:P]], device='cuda'), past_key_values=cache, use_cache=True, logits_to_keep=1)
            for i in range(NC):
                CAP_['step'] = i; mod(torch.tensor([[ids[P + i]]], device='cuda'), past_key_values=cache, use_cache=True, logits_to_keep=1)
        kpre, vpre, qpre, kmask = CAP_['pre']; att = mod.model.layers[l].self_attn
        mine = _think_key_pruner_query_driven(kpre[:, :, :P - R], qpre, pp)[1]
        row_ = {'layer': l, 'mask_match': bool((mine == kmask).all())}
        kd = [CAP_[i][0] for i in range(NC) if i in CAP_]
        for tag, i in (('first', 0), ('final', NC - 1)):
            kdec, vdec, qdec, kc, vc = CAP_[i]
            # rebuild the raw decode keys 8192..t from the cache's FP residual (it holds them unchanged) and replay
            Kraw = torch.cat([kpre, kc[:, :, P:]], 2); Kr = replay_k(Kraw, mine[0], pb)
            row_[f'key_maxabs_{tag}'] = float((Kr - kc).abs().max())
            row_[f'resid_is_raw_{tag}'] = bool(torch.equal(kc[:, :, -1:], kdec))
            nh = qdec.shape[1]; rep = nh // kc.shape[1]
            def o(Kx, Vx):
                s = (qdec[0].float() @ Kx[0].float().repeat_interleave(rep, 0).transpose(-1, -2)) * att.scaling
                return torch.einsum('htd,ohd->to', s.softmax(-1) @ Vx[0].float().repeat_interleave(rep, 0), att.o_proj.weight.float().view(-1, nh, qdec.shape[-1]))
            Vraw = torch.cat([vpre, vc[:, :, P:]], 2); T_ = Vraw.shape[2]
            vsel = (torch.arange(T_, device=Vraw.device) >= SINK) & (torch.arange(T_, device=Vraw.device) < P - R + i + 1)
            Vr = torch.where(vsel[None, None, :, None], v_cache_rt(Vraw), Vraw)      # same V replay as the probe
            oc = o(kc, vc); om = o(Kr, Vr)
            row_[f'v_maxabs_{tag}'] = float((Vr - vc).abs().max())
            row_[f'out_relerr_{tag}'] = float((om - oc).norm() / oc.norm())
            row_[f'out_relerr_rawv_{tag}'] = float((o(Kr, Vraw) - oc).norm() / oc.norm())
        PAR_rows.append(row_); print(f'[parity] {row_}', flush=True)
    KIVIFakeCache.update = _upd
    for k_, v_ in save.items(): setattr(cfg, k_, v_)
    PAR = dict(parity_layers=np.array([r_['layer'] for r_ in PAR_rows]), parity_mask_match=np.array([r_['mask_match'] for r_ in PAR_rows]),
               **{f'parity_{f}_{t}': np.array([r_[f'{f}_{t}'] for r_ in PAR_rows]) for f in ('key_maxabs', 'v_maxabs', 'out_relerr', 'out_relerr_rawv', 'resid_is_raw') for t in ('first', 'final')})
    PAR['parity_pass'] = np.array(bool(PAR['parity_mask_match'].all() and (PAR['parity_key_maxabs_first'] <= 1e-3).all() and (PAR['parity_key_maxabs_final'] <= 1e-3).all()
                                       and (PAR['parity_out_relerr_first'] <= 1e-3).all() and (PAR['parity_out_relerr_final'] <= 1e-3).all()))
    print(f'[parity] pass {bool(PAR["parity_pass"])}', flush=True)

san_rel = SAN / SIG.sum(-1); SAN_PASS = bool((san_rel <= 1e-6).all())
print(f'[sanity a] 16-bit p0 err/sig max {san_rel.max():.3e} pass {SAN_PASS} | [sanity c] planted pass {bool(PL["planted_pass"])} | transferred self-fallback {bool(TRANS_SELF)}', flush=True)
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
np.savez(a.out, err=ERR, err_rawv=ERR_RAWV, err_p0=ERR0, sig=SIG, sanity_fp_p0_err=SAN, sanity_fp_p0_rel=san_rel, sanity_pass=np.array(SAN_PASS), jaccard_prune=JAC,
         mq_cont=MQD, copy=COPY, layers=np.array(LAY), kbits=np.array(KB), p=np.array(PS), sources=np.array(SRC), bytes=BYTES, bytes_p0=BYTES_P0, cap=np.array(CAP),
         calib_docs=np.array(CALIB), transfer_self_fallback=TRANS_SELF, kbits_s0le=np.array([x[0] for x in arch['q']['k']]), kp_s0le=np.array(arch['p']['k']),
         doc_ids_head=np.array([d_[:8] for d_ in DOCS]), **PL, **PAR)
print('[probe] saved', a.out, 'fields: err[doc,layer,src,kbits,p,t] sig[doc,layer,t] bytes[kbits,p]', flush=True)
