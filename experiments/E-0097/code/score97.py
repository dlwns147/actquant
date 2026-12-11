"""E-0097 hybrid long-trace scorer. Teacher-forced dNLL of ONE attention component (layer's K or V at width w) with everything else fp KV
(W4 packed and fp32 state as deployed), on a given fp trace (prompt ids + generated ids).
Rule = the decode-exact one of engine93hq / hyb93hp (EngineR fake reference): K, V stored rotated (x @ H, fp32 product -> BF16); a query at position p >= L (L = prompt length)
sees the keys j < target(p) = ((p - 32) // 32) * 32 (p > 32, else 0) KIVI-quantized at width w (K: groups of 32 tokens per channel, fq_masked; V: groups of 32 channels, fq_asym),
the keys j in [target(p), p] in BF16; queries of the prompt (p < L, batch-1 fp prefill in production) see everything fp. Scores fp32 (q @ H) . K, softmax fp32, P . V fp32, @ H^T -> BF16.
dNLL = mean over generated targets (lp_fp - lp_q), lp = log_softmax(bf16 logits.float()) of the generated token; long = all targets, short = first 1,024.
Other attention layers: the model's own sdpa (the fp reference pass is the plain model)."""
import torch
import hyb93hp as HP
from e61 import fq_masked, fq_asym

_ST = dict(lid=None, part=None, w=None, L=None)
_installed = False


def target(p):
    return ((p - 32) // 32) * 32 if p > 32 else 0


def _install():
    global _installed
    if _installed: return
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    prev = ALL_ATTENTION_FUNCTIONS['sdpa']

    def fn(module, q, k, v, mask, scaling=None, **kw):
        if _ST['lid'] is not None and module.layer_idx == _ST['lid']:
            return comp_attn(q, k, v, scaling, _ST['part'], _ST['w'], _ST['L']), None
        return prev(module, q, k, v, mask, scaling=scaling, **kw)
    ALL_ATTENTION_FUNCTIONS['sdpa'] = fn; _installed = True


@torch.no_grad()
def comp_attn(q, k, v, scaling, part, w, L, CH=1024):
    """q [1,H,T,D], k / v [1,nkv,T,D] (post rope, BF16) -> [1,T,H,D] (sdpa's output layout)."""
    _, Hh, T, D = q.shape; nkv = k.shape[1]; R_ = Hh // nkv; dev = q.device; Hm = HP.hadamard(D, dev)
    qr = q[0].float() @ Hm                                     # [H,T,D] fp32
    Kr, Vr = HP.rot(k[0]), HP.rot(v[0])                       # [nkv,T,D] BF16
    T32 = (T // 32) * 32
    Kq, Vq = Kr, Vr
    if part == 'K': Kq = Kr.clone(); Kq[:, :T32] = fq_masked(Kr[None, :, :T32], w, 32, -2, None)[0]
    else: Vq = Vr.clone(); Vq[:, :T32] = fq_asym(Vr[None, :, :T32], w, 32, -1)[0]
    Kf, Kqf, Vf, Vqf = Kr.float(), Kq.float(), Vr.float(), Vq.float()
    out = torch.empty(T, Hh, D, dtype=torch.bfloat16, device=dev)
    j = torch.arange(T, device=dev)
    for c0 in range(0, T, CH):
        c1 = min(T, c0 + CH); p = torch.arange(c0, c1, device=dev)
        tg = torch.where(p > 32, ((p - 32) // 32) * 32, torch.zeros_like(p)); tg = torch.where(p >= L, tg, torch.zeros_like(p))
        vis = j[None, :] < tg[:, None]                              # [c, T] quantized-visible
        causal = j[None, :] <= p[:, None]
        qc = qr[:, c0:c1].reshape(nkv, R_ * (c1 - c0), D)
        sf = (qc @ Kf.transpose(1, 2)).view(nkv, R_, c1 - c0, T)
        if part == 'K':
            sq = (qc @ Kqf.transpose(1, 2)).view(nkv, R_, c1 - c0, T); s = torch.where(vis, sq, sf) * scaling
        else: s = sf * scaling
        s = torch.where(causal, s, float('-inf')); P = torch.softmax(s, -1)
        if part == 'V':
            Pq = torch.where(vis, P, torch.zeros_like(P)); Pf = P - Pq
            o = (Pq.view(nkv, -1, T) @ Vqf) + (Pf.view(nkv, -1, T) @ Vf)
        else: o = P.view(nkv, -1, T) @ Vf
        o = o.view(nkv, R_, c1 - c0, D).reshape(Hh, c1 - c0, D)
        out[c0:c1] = (o @ Hm.t()).to(torch.bfloat16).transpose(0, 1)
        del sf, s, P
    return out[None]


@torch.no_grad()
def lp_pass(model, ids, L, comp=None, att=None, CH=1024):
    """log p(generated token) for every target (positions L-1 .. T-2). comp = (attention-layer index j in 0..7, 'K' | 'V', w) or None (plain fp pass)."""
    _install()
    if comp is None: _ST.update(lid=None)
    else: _ST.update(lid=att[comp[0]], part=comp[1], w=comp[2], L=L)
    x = torch.tensor([ids], device=next(model.parameters()).device)
    try: h = model.model(input_ids=x, use_cache=False).last_hidden_state[0]
    finally: _ST.update(lid=None)
    T = len(ids); tg = torch.tensor(ids[L:], device=x.device); hs = h[L - 1:T - 1]; out = []
    for c0 in range(0, hs.shape[0], CH):
        lg = model.lm_head(hs[c0:c0 + CH]).float(); out.append(torch.log_softmax(lg, -1).gather(1, tg[c0:c0 + CH, None])[:, 0])
    return torch.cat(out).double()


def dnll(lp_fp, lp_q, short=1024):
    d = lp_fp - lp_q
    return float(d.mean()), float(d[:short].mean())
