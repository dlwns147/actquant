"""E-0098 exec_2: teacher-forced dNLL of a JOINT KV configuration (several attention layers at once) on a given fp trace. Generalises E-0097 score97.comp_attn (one layer, one part, one width).
Same decode-exact rule as score97 / hyb93hp EngineR: K, V stored rotated (x @ H fp32 -> BF16); a query at p >= L (L = prompt length) sees the positions j < tg(p) = ((p - 32) // 32) * 32 (p > 32) stored,
the rest BF16; prompt queries (p < L) see everything fp. Spec per attention layer (layer_idx -> dict), 'kind':
  static  bk, bv                      width of K / V codes (None = that part fp); K per channel groups of 32 tokens (fq_masked), V per token groups of 32 channels (fq_asym) - the engine's KIVI + Hadamard codec.
  chain   ws, until                   progressive widths: stage s holds while p < until[s]; position j is packed at stage(t_pack(j)) and re-quantized (dequantized values) at every later stage change:
                                      chain Q_{w_b}(...Q_{w_a}(x)); a width >= 16 = no quantization. PM-KVQ 16 -> 8 -> 4 -> F (aliased, quality-only) and E-0097 arm 6 (4 -> 2) are chains.
  keep    bk, bv, keep[T] bool        static widths, but positions with keep[j] stay fp (MultiAlloc top-k tokens per group of 128).
  keepma  bk, bv, kper                as keep, the mask computed inside the layer by ma_keep() from the layer's own q / k / v (causal per group).
  seal    K, V, sink, window, block   SealKV (2612.02036) reference simulator (sealkv_hf.TrellisQuantizer, block-mean path): sink positions and the last `window` positions fp, sealed blocks of 16 coded once; attention in the codec's own RHT basis.
Visible-stored set for seal: sink <= j < block * ((p + 1 - window) // block).
"""
import os, sys, torch
import hyb93hp as HP
from e61 import fq_masked, fq_asym
SEALKV_REPO = '/SSD/actquant_rloop/work/rloop/experiments/E-0098/code/third_party/sealkv_ref'    # copy of the official Apache-2.0 repo Dao-AILab/sealkv-kv-quant-inference (sealkv/, sealkv_hf/), commit as cloned 2026-12-11
_SP = dict(specs={}, L=0); _installed = False
def set_sealkv(path): globals()['SEALKV_REPO'] = path

def tg(p): return ((p - 32) // 32) * 32 if p > 32 else 0
def t_pack(j, L):
    """sequence length at which position j is packed: prompt positions below tg(L) at join (time L), later ones when their 32-group is complete."""
    return L if j < tg(L) else 32 * (j // 32) + 64
def stage_of(p, until): return sum(1 for u in until if p >= u)

def _fqK(x, w): return x if w is None or w >= 16 else fq_masked(x[None], w, 32, -2, None)[0]       # [nkv, T32, D], groups of 32 tokens per channel
def _fqV(x, w): return x if w is None or w >= 16 else fq_asym(x[None], w, 32, -1)[0]

def _install():
    global _installed
    if _installed: return
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    prev = ALL_ATTENTION_FUNCTIONS['sdpa']
    def fn(module, q, k, v, mask, scaling=None, **kw):
        sp = _SP['specs'].get(module.layer_idx)
        if sp is not None: return spec_attn(q, k, v, scaling, sp, _SP['L']), None
        return prev(module, q, k, v, mask, scaling=scaling, **kw)
    ALL_ATTENTION_FUNCTIONS['sdpa'] = fn; _installed = True

def _seal_quantizers(sp, D):
    if SEALKV_REPO not in sys.path: sys.path.insert(0, SEALKV_REPO)
    import sealkv_hf.quantizer as SQ, seal98
    from sealkv_hf.quantizer import TrellisQuantizer, SimConfig
    if not hasattr(SQ, '_quantize_repo'): SQ._quantize_repo = SQ._quantize
    # exec_4: the repo's CUDA encoders have no sm_120 kernel; seal98.quantize = trellis_ref's symbols on any device. SEAL98_BACKEND=repo restores the repo's own choice.
    SQ._quantize = SQ._quantize_repo if os.environ.get('SEAL98_BACKEND') == 'repo' else seal98.quantize
    return {r: TrellisQuantizer(SimConfig(K=sp[r], T=sp.get('T', 128), block_mean_size=sp.get('block', 16)), head_dim=D) for r in ('K', 'V')}

def _variants(sp, q, k, v, T, L, dev, Hm):
    """-> (Kvars, Vvars, vid_fn(p [c], j [T]) -> int8 [c, T] with -1 = fp, rot(Hm), Kf, Vf)."""
    kind = sp['kind']; T32 = (T // 32) * 32; j = torch.arange(T, device=dev)
    Kr, Vr = (k[0].float() @ Hm).to(k.dtype), (v[0].float() @ Hm).to(v.dtype)
    if kind in ('static', 'keep', 'keepma'):
        Kq = Vq = None
        if sp.get('bk') is not None: Kq = Kr.clone(); Kq[:, :T32] = _fqK(Kr[:, :T32], sp['bk'])
        if sp.get('bv') is not None: Vq = Vr.clone(); Vq[:, :T32] = _fqV(Vr[:, :T32], sp['bv'])
        keep = sp['keep'].to(dev) if kind == 'keep' else (ma_keep(k, v, q, sp['bk'], sp['kper'], sp.get('group', 128)) if kind == 'keepma' else None)
        def vid(p):
            t = torch.where(p > 32, ((p - 32) // 32) * 32, torch.zeros_like(p)); t = torch.where(p >= L, t, torch.zeros_like(p))
            m = (j[None, :] < t[:, None]); m = m & ~keep[None, :] if keep is not None else m
            return torch.where(m, 0, -1).to(torch.int8)
        return ([Kq] if Kq is not None else []), ([Vq] if Vq is not None else []), vid, Kr, Vr
    if kind == 'chain':
        ws, until = sp['ws'], sp['until']; ns = len(ws); a = torch.tensor([stage_of(t_pack(int(x), L), until) for x in range(T)], device=dev)   # stage at pack time, per position
        pairs = {}; Kv, Vv = [], []
        for sa in range(ns):
            for sb in range(sa, ns):
                chain = [w for w in ws[sa:sb + 1] if w < 16]
                if not chain: pairs[(sa, sb)] = -1; continue
                kk, vv = Kr[:, :T32], Vr[:, :T32]
                for w in chain: kk, vv = _fqK(kk, w), _fqV(vv, w)
                Kq = Kr.clone(); Kq[:, :T32] = kk; Vq = Vr.clone(); Vq[:, :T32] = vv; pairs[(sa, sb)] = len(Kv); Kv.append(Kq); Vv.append(Vq)
        tab = torch.full((ns, ns), -1, dtype=torch.int8, device=dev)
        for (sa, sb), m in pairs.items(): tab[sa, sb] = m
        def vid(p):
            t = torch.where(p > 32, ((p - 32) // 32) * 32, torch.zeros_like(p)); t = torch.where(p >= L, t, torch.zeros_like(p))
            b = torch.tensor([stage_of(int(x), until) for x in p.tolist()], device=dev)
            idx = tab[a[None, :].expand(len(p), -1).clamp(max=ns - 1), b[:, None].expand(-1, T)]
            idx = torch.where(b[:, None] >= a[None, :], idx, torch.full_like(idx, -1))
            return torch.where(j[None, :] < t[:, None], idx, torch.full_like(idx, -1))
        return Kv, Vv, vid, Kr, Vr
    raise ValueError(kind)

@torch.no_grad()
def spec_attn(q, k, v, scaling, sp, L, CH=1024):
    """q [1,H,T,D], k / v [1,nkv,T,D] (post rope, BF16) -> [1,T,H,D]."""
    _, Hh, T, D = q.shape; nkv = k.shape[1]; R_ = Hh // nkv; dev = q.device
    if sp['kind'] == 'seal': return _seal_attn(q, k, v, scaling, sp, L, CH)
    Hm = HP.hadamard(D, dev); qr = q[0].float() @ Hm
    Kv, Vv, vid, Kr, Vr = _variants(sp, q, k, v, T, L, dev, Hm)
    Kf, Vf = Kr.float(), Vr.float(); Kqf = [x.float() for x in Kv]; Vqf = [x.float() for x in Vv]
    out = torch.empty(T, Hh, D, dtype=torch.bfloat16, device=dev); j = torch.arange(T, device=dev)
    for c0 in range(0, T, CH):
        c1 = min(T, c0 + CH); p = torch.arange(c0, c1, device=dev); ids = vid(p); causal = j[None, :] <= p[:, None]
        qc = qr[:, c0:c1].reshape(nkv, R_ * (c1 - c0), D)
        sf = (qc @ Kf.transpose(1, 2)).view(nkv, R_, c1 - c0, T); s = sf
        if Kqf:
            s = sf.clone()
            for m, Kq in enumerate(Kqf): s = torch.where(ids == m, (qc @ Kq.transpose(1, 2)).view(nkv, R_, c1 - c0, T), s)
        s = torch.where(causal, s * scaling, float('-inf')); P = torch.softmax(s, -1)
        if Vqf:
            o = 0; Pf = P
            for m, Vq in enumerate(Vqf):
                Pm = torch.where(ids == m, P, torch.zeros_like(P)); Pf = Pf - Pm; o = o + (Pm.view(nkv, -1, T) @ Vq)
            o = o + (Pf.view(nkv, -1, T) @ Vf)
        else: o = P.view(nkv, -1, T) @ Vf
        o = o.view(nkv, R_, c1 - c0, D).reshape(Hh, c1 - c0, D)
        out[c0:c1] = (o @ Hm.t()).to(torch.bfloat16).transpose(0, 1)
        del sf, s, P
    return out[None]

@torch.no_grad()
def _seal_attn(q, k, v, scaling, sp, L, CH):
    _, Hh, T, D = q.shape; nkv = k.shape[1]; R_ = Hh // nkv; dev = q.device
    if SEALKV_REPO not in sys.path: sys.path.insert(0, SEALKV_REPO)
    from sealkv.rotation import matrices
    Hm, Hinv = matrices(dev, D, 0); Qz = _seal_quantizers(sp, D); sink, win, B_ = sp.get('sink', 128), sp.get('window', 256), sp.get('block', 16)
    qr = q[0].float() @ Hm; Kf = (k[0].float() @ Hm).to(k.dtype).float(); Vf = (v[0].float() @ Hm).to(v.dtype).float()
    n = (T // B_) * B_; Kq = Kf.clone(); Vq = Vf.clone()
    if n > sink:
        for X, Qr, R in ((k, Qz['K'], Kq), (v, Qz['V'], Vq)):
            R[:, sink:n] = Qr.encode_decode(X[:, :, sink:n].to(torch.bfloat16)).float()[0]     # blocks aligned at sink (multiple of 16); block means over the block, coded once
    out = torch.empty(T, Hh, D, dtype=torch.bfloat16, device=dev); j = torch.arange(T, device=dev)
    for c0 in range(0, T, CH):
        c1 = min(T, c0 + CH); p = torch.arange(c0, c1, device=dev)
        t = torch.clamp(((p + 1 - win) // B_) * B_, min=0); t = torch.where(p >= L, t, torch.zeros_like(t))
        vis = (j[None, :] >= sink) & (j[None, :] < t[:, None]); causal = j[None, :] <= p[:, None]
        qc = qr[:, c0:c1].reshape(nkv, R_ * (c1 - c0), D)
        sf = (qc @ Kf.transpose(1, 2)).view(nkv, R_, c1 - c0, T); sq = (qc @ Kq.transpose(1, 2)).view(nkv, R_, c1 - c0, T)
        s = torch.where(causal, torch.where(vis, sq, sf) * scaling, float('-inf')); P = torch.softmax(s, -1)
        Pq = torch.where(vis, P, torch.zeros_like(P)); o = (Pq.view(nkv, -1, T) @ Vq) + ((P - Pq).view(nkv, -1, T) @ Vf)
        o = o.view(nkv, R_, c1 - c0, D).reshape(Hh, c1 - c0, D); out[c0:c1] = (o @ Hinv).to(torch.bfloat16).transpose(0, 1)
    return out[None]

def ma_keep(k_states, v_states, q_states, bits, kper, group=128, pool=64):
    """MultiAlloc token importance (joint.py _evaluate_protection_curve score, per group of `group` tokens, causal inside the group): returns keep [T] bool (top-kper tokens of every complete group; the open tail group is scored when it completes -> not kept)."""
    import torch as t
    def rn(x):
        x = x.float(); med = x.median(); q75 = x.quantile(0.75); q25 = x.quantile(0.25); return (x - med) / (q75 - q25 + 1e-6)
    T = k_states.shape[-2]; keep = t.zeros(T, dtype=t.bool, device=k_states.device)
    T32 = (T // 32) * 32; Kq = k_states[0].clone(); Vq = v_states[0].clone()
    if T32: Kq[:, :T32] = _fqK(k_states[0][:, :T32], bits); Vq[:, :T32] = _fqV(v_states[0][:, :T32], bits)
    Kq, Vq = Kq.unsqueeze(0), Vq.unsqueeze(0)
    for st in range(0, (T // group) * group, group):
        sl = slice(st, st + group)
        kn = k_states[:, :, sl].float().pow(2).mean(dim=(0, 1, 3)).sqrt(); vn = v_states[:, :, sl].float().pow(2).mean(dim=(0, 1, 3)).sqrt(); qn = q_states[:, :, sl].float().pow(2).mean(dim=(0, 1, 3)).sqrt()
        ke = (k_states[:, :, sl] - Kq[:, :, sl]).float().pow(2).mean(dim=(0, 1, 3)); ve = (v_states[:, :, sl] - Vq[:, :, sl]).float().pow(2).mean(dim=(0, 1, 3))
        pos = t.arange(st, st + group, device=k_states.device, dtype=t.float32) / max(T - 1, 1); ce = t.linspace(1.0, 0.0, steps=group, device=k_states.device)
        sc = (rn(kn) + rn(vn) + 0.5 * rn(qn) + 2.0 * rn(ke) + 2.0 * rn(ve) + 0.25 * rn(ce) + 0.1 * rn(pos)).clamp_min(0.0)
        top = t.topk(sc, k=min(pool, group)).indices[:kper]; keep[st + top] = True
    return keep

@torch.no_grad()
def lp_pass_cfg(model, ids, L, specs, CH=1024):
    """log p(generated token) for every target (positions L-1 .. T-2) with `specs` ({attention layer_idx: spec}); specs = {} is the plain fp pass."""
    _install(); _SP.update(specs=specs, L=L)
    x = torch.tensor([ids], device=next(model.parameters()).device)
    try: h = model.model(input_ids=x, use_cache=False).last_hidden_state[0]
    finally: _SP.update(specs={})
    T = len(ids); tgt = torch.tensor(ids[L:], device=x.device); hs = h[L - 1:T - 1]; out = []
    for c0 in range(0, hs.shape[0], CH):
        lg = model.lm_head(hs[c0:c0 + CH]).float(); out.append(torch.log_softmax(lg, -1).gather(1, tgt[c0:c0 + CH, None])[:, 0])
    return torch.cat(out).double()

def specs_static(att, K, V): return {att[j]: dict(kind='static', bk=K[j], bv=V[j]) for j in range(len(att))}
def specs_chain(att, ws_by_layer, until_by_layer): return {att[j]: dict(kind='chain', ws=ws_by_layer[j], until=until_by_layer[j]) for j in range(len(att))}
