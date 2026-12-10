"""E-0093 step 11: the fake-quant path of rule (a) (rot_kept=True), the reference for engine93sp2.

A copy of the search_tf5 fake rule as engine93x mode 'fake' runs it (bf16 K / V buffers, bf16 attention kernel engine93x.attn_decode),
with the quantize-dequantize step replaced when rot_kept=True:
  x_st = scatter_kept( deq(Q(gather(x, kept) @ Hk)) @ Hk^T ),  pruned channels 0
(K: per-channel groups of kg tokens; V: per-token groups of vg over the kept rotated channels, last group partial). Masks: the same
ThinK pruner functions on the unrotated post-RoPE K / V at prefill (engine93sp.prefill, shared). Sink / ring as engine93sp:
K sink (< fk) = m * K when the prompt has a quantized region, V sink positions m * V once they leave the ring, rings raw.
rot_kept=False is not implemented here (the old rule = engine93x mode 'fake')."""
import torch
import engine93x as X, engine93sp as SP, engine93sp2 as SP2
from engine93x import R, SINK, MF, CH, quant_codes, _pad
from engine93sp2 import bhad, qtok, deq_t


class Engine(X.Engine):
    def __init__(s, model, rot_kept=True):
        assert rot_kept, 'rot_kept=False: use engine93x mode fake'
        super().__init__(model, mode='fake'); kc = s.kc; s.think = bool(getattr(kc, 'enable_think', False))
        s.kpd = [int(x or 0) for x in kc.k_pruning_dim]; s.vpd = [int(x or 0) for x in kc.v_pruning_dim]
        s.dk = [128 - (p if s.think else 0) for p in s.kpd]; s.dv = [128 - (p if s.think else 0) for p in s.vpd]
        s.HK = [bhad(d, dtype=torch.bfloat16) for d in s.dk]; s.HV = [bhad(d, dtype=torch.bfloat16) for d in s.dv]
        s.fk = [-(-SINK // int(g)) * int(g) for g in kc.k_group_size]

    def alloc(s, B, Tmax):
        super().alloc(B, Tmax); s.kpre = torch.zeros(B, device='cuda', dtype=torch.int32)

    prefill = SP.Engine.prefill                        # raw prefill + masks (same code as the packed engine), then _store_raw below

    def _kept(s, M, l, r):
        return torch.stack([torch.nonzero(M[l, r][h]).flatten() for h in range(8)])     # (8, Dk)

    def _fk(s, l, r, x):
        """x (8, L, 128) raw K -> rule-(a) stored K (8, L, 128)."""
        idx = s._kept(s.km, l, r); dk = idx.shape[1]; g, b = int(s.kc.k_group_size[l]), int(s.kc.k_bits[l])
        xr = torch.gather(x, -1, idx[:, None, :].expand(8, x.shape[1], dk)) @ s.HK[l]
        q, sc, mn = quant_codes(xr.transpose(1, 2)[None].contiguous(), g, b)
        L = x.shape[1]; d = deq_t(q, sc.repeat_interleave(g, -1), mn.repeat_interleave(g, -1))[0].transpose(1, 2) @ s.HK[l].T
        return torch.zeros_like(x).scatter_(-1, idx[:, None, :].expand(8, L, dk), d)

    def _fv(s, l, r, x):
        """x (8, T, 128) raw V -> rule-(a) stored V."""
        idx = s._kept(s.vm, l, r); dv = idx.shape[1]; g, b = int(s.kc.v_group_size[l]), int(s.kc.v_bits[l])
        xr = torch.gather(x, -1, idx[:, None, :].expand(8, x.shape[1], dv)) @ s.HV[l]
        q, sc, mn = qtok(xr, g, b); ng = sc.shape[-1]
        rep = torch.tensor([min(g, dv - j * g) for j in range(ng)], device=x.device)
        d = deq_t(q, sc.repeat_interleave(rep, -1), mn.repeat_interleave(rep, -1)) @ s.HV[l].T
        return torch.zeros_like(x).scatter_(-1, idx[:, None, :].expand(8, x.shape[1], dv), d)

    def _store_raw(s, l, r, k, v, n):
        K, V = s.K[l], s.V[l]; f = s.fk[l]; kq_end = (n // R) * R
        K[r, :, :n] = k; V[r, :, :n] = v
        if kq_end > 0: K[r, :, :f] = k[:, :f] * s.km[l, r][:, None, :]
        for a in range(0, kq_end, R):
            f0 = f if a == 0 else 0; K[r, :, a + f0:a + R] = s._fk(l, r, k[:, a + f0:a + R])
        nq = max(0, min(SINK, n - R)); V[r, :, :nq] = v[:, :nq] * s.vm[l, r][:, None, :]
        if n - R > SINK: V[r, :, SINK:n - R] = s._fv(l, r, v[:, SINK:n - R])

    def _step(s, toks, lens, r0):
        A = len(toks); dev = 'cuda'; rows = torch.arange(r0, r0 + A, device=dev); ln = torch.tensor(lens, device=dev)
        ln32 = ln.to(torch.int32); lnp = _pad(ln, MF); nch = (max(lens) + 1 + CH - 1) // CH
        x = s.m.model.embed_tokens(_pad(torch.tensor(toks, device=dev), MF)[:, None]); cos, sin = s.m.model.rotary_emb(x, lnp[:, None])
        new = [n + 1 for n in lens]; kr = [i for i, n in enumerate(new) if n % R == 0]; vr = [i for i, n in enumerate(new) if n > R]
        for l, lay in enumerate(s.layers):
            at = lay.self_attn; h = lay.input_layernorm(x)
            q = at.q_norm(at.q_proj(h).view(MF, 1, 32, 128)).transpose(1, 2); k = at.k_norm(at.k_proj(h).view(MF, 1, 8, 128)).transpose(1, 2)
            v = at.v_proj(h).view(MF, 1, 8, 128); q, k = s.rope(q, k, cos, sin)
            K, V = s.K[l], s.V[l]; K[rows, :, ln] = k[:A, :, 0]; V[rows, :, ln] = v[:A, 0]
            o = _pad(X.attn_decode(q[:A, :, 0], ln32, K[r0:], V[r0:], nch), MF).to(torch.bfloat16)
            x = x + at.o_proj(o.reshape(MF, 1, 4096)); x = x + lay.mlp(lay.post_attention_layernorm(x))
            for i in kr:
                r = r0 + i; a = new[i] - R; f0 = s.fk[l] if a == 0 else 0
                if f0: K[r, :, :f0] = K[r, :, :f0] * s.km[l, r][:, None, :]
                K[r, :, a + f0:a + R] = s._fk(l, r, K[r, :, a + f0:a + R].clone())
            for i in vr:
                r = r0 + i; p = new[i] - R - 1
                V[r, :, p] = V[r, :, p] * s.vm[l, r] if p < SINK else s._fv(l, r, V[r, :, p:p + 1].clone())[:, 0]
        return s.m.lm_head(s.m.model.norm(x))[:, 0].float()[:A]
