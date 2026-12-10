"""E-0093 step 15: fake path of engine93pg (progressive KV, E-0089 arm 6) = fake93k3 + a per-row switch.
Per row: the cfg's bits (KV4) for the first s generated tokens; after the step that stores the s-th generated token the row's stored
bf16 K / V are quantized again at `lo` bits with the same rule (fake93k._fk / _fv: x_st = deq(Q(x @ H)) @ H^T), K over its quantized
groups [fk, ke) and V over [SINK, ve) in one call each; later K groups / V tokens are quantized from raw at `lo` bits.
No ThinK pruning (as engine93pg)."""
import torch
import fake93k3 as FK3
from engine93x import R, SINK
from engine93sp2 import qtok, deq_t
from engine93x import quant_codes


class Engine(FK3.Engine):
    def __init__(s, model, s_switch, p, L, lo=2):
        super().__init__(model, rot_kept=True); assert not s.prune
        s.S, s.p, s.L, s.lo = int(s_switch), int(p), int(L), int(lo)

    def alloc(s, B, Tmax):
        super().alloc(B, Tmax); s.phh = [0] * B; s.n0 = [0] * B; s.switch_log = []

    def _kb(s, l, r): return s.lo if s.phh[r] else int(s.kc.k_bits[l])
    def _vb(s, l, r): return s.lo if s.phh[r] else int(s.kc.v_bits[l])

    def _fk(s, l, r, x, b=None):
        """fake93k._fk with the row's bits."""
        b = s._kb(l, r) if b is None else b
        idx = s._kept(s.km, l, r); dk = idx.shape[1]; g = int(s.kc.k_group_size[l])
        xr = torch.gather(x, -1, idx[:, None, :].expand(8, x.shape[1], dk)) @ s.HK[l]
        q, sc, mn = quant_codes(xr.transpose(1, 2)[None].contiguous(), g, b)
        L = x.shape[1]; d = deq_t(q, sc.repeat_interleave(g, -1), mn.repeat_interleave(g, -1))[0].transpose(1, 2) @ s.HK[l].T
        return torch.zeros_like(x).scatter_(-1, idx[:, None, :].expand(8, L, dk), d)

    def _fv(s, l, r, x, b=None):
        b = s._vb(l, r) if b is None else b
        idx = s._kept(s.vm, l, r); dv = idx.shape[1]; g = int(s.kc.v_group_size[l])
        xr = torch.gather(x, -1, idx[:, None, :].expand(8, x.shape[1], dv)) @ s.HV[l]
        q, sc, mn = qtok(xr, g, b); ng = sc.shape[-1]
        rep = torch.tensor([min(g, dv - j * g) for j in range(ng)], device=x.device)
        d = deq_t(q, sc.repeat_interleave(rep, -1), mn.repeat_interleave(rep, -1)) @ s.HV[l].T
        return torch.zeros_like(x).scatter_(-1, idx[:, None, :].expand(8, x.shape[1], dv), d)

    @torch.no_grad()
    def prefill(s, ids, r):
        s.phh[r] = 0; s.n0[r] = len(ids); lg = super().prefill(ids, r)
        if s.S == 0 and s.S < s.L: s.requant(r, len(ids))
        return lg

    @torch.no_grad()
    def requant(s, r, nlen):
        """the stored bf16 values of row r, positions [0, nlen), quantized again at lo bits (K groups [fk, ke), V [SINK, ve))."""
        ke = (nlen // R) * R; ve = nlen - R
        for l in range(s.nl):
            f = s.fk[l]
            if ke > f: s.K[l][r, :, f:ke] = s._fk(l, r, s.K[l][r, :, f:ke].clone(), s.lo)
            if ve > SINK: s.V[l][r, :, SINK:ve] = s._fv(l, r, s.V[l][r, :, SINK:ve].clone(), s.lo)
        s.phh[r] = 1; s.switch_log.append((r, nlen))

    def move(s, src, dst, n):
        super().move(src, dst, n); s.phh[dst] = s.phh[src]; s.n0[dst] = s.n0[src]

    def _step(s, toks, lens, r0):
        out = super()._step(toks, lens, r0)
        for i, n in enumerate(lens):
            r = r0 + i
            if s.phh[r] == 0 and s.S < s.L and n + 1 - s.n0[r] >= s.S: s.requant(r, n + 1)
        return out
