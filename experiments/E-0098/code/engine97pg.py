"""E-0097 exec_4 (arm 6): progressive KV4 -> KV2 on the hybrid, attention layers only. Port of engine93pg's switch rule onto engine97's per-layer buffers.
Rule (engine93pg / fake93pg): a row stores KV at 4 bits (K: groups of 32 tokens per channel, V: groups of 32 channels per token, Hadamard-rotated, as engine97) for its first s
generated tokens; after the step in which its generated count reaches s, every packed position [0, done) is re-quantized in place of the KV4 values:
x4 = deq4 (BF16) @ H^T (fp32 product -> BF16), codes2 = Q2(rot(x4)) (same E-0080 quant_pack at 2 bits); positions packed later (K groups completing later, V tokens leaving the ring later)
are quantized from their raw rotated values at 2 bits. The BF16 ring (W) and the recurrent state are untouched.
DIFFERENCE from engine93pg (reason: the E-0080 attention kernels need a contiguous [rows, D, T*b/32] tensor per call, so the 4- and 2-bit layouts cannot be strided views of one arena):
each attention layer holds two buffer sets: 4-bit with capacity T4 (>= prompt reservation p + s + margin, multiple of 1,024) and 2-bit with capacity Tcap. Their bytes are both charged
(nbytes()); no aliasing. The 4-bit set is dead after a row's switch but stays allocated. A row whose phase is 0 reads the 4-bit set, phase 1 the 2-bit set; attention is evaluated per phase
for the rows of that phase (a phase with no row is skipped) and selected per row, each row is computed by the same kernels at the same split counts whatever the other rows' phases.
s >= the generation cap (no switch possible) allocates no 2-bit set and T4 = Tcap, so the engine is engine97 uniform KV4 (known answer)."""
import torch
import hyb93b as H
import hyb93hp as HP
import engine93hq as Q
import engine97 as E
from engine93hq import qunpack
MF, W, G, SPLIT_T = HP.MF, HP.W, HP.G, HP.SPLIT_T


class PKLayerPG97(E.PKLayer97):
    """base = the 4-bit set (capacity T4); b2 = the 2-bit set (capacity Tcap, windows shared)."""
    def __init__(s, nkv, D, T4, Tcap, dev, phase, two=True):
        super().__init__(nkv, D, T4, 4, 4, dev)
        s.phase = phase; s.T4 = T4; s.TcapFull = Tcap; s.b2 = None
        s.Tref = Tcap if two else T4      # exec_5: the 4-bit set's softmax / split-sum run at the uniform engine's Tcap shape (zero / -inf padded), so phase 0 == uniform KV4 bitwise
        if two:
            s.b2 = E.PKLayer97(nkv, D, Tcap, 2, 2, dev); s.b2.wk = s.wk; s.b2.wv = s.wv      # one ring

    def pack(s, r, d0, t):
        if s.phase[r] == 0:
            assert t <= s.T4, f'4-bit set full: {t} > {s.T4}'
            return super().pack(r, d0, t)
        return s.b2.pack(r, d0, t)

    def nbytes(s):
        n = super().nbytes()
        if s.b2 is not None: n += s.b2.nbytes() - sum(t.numel() * t.element_size() for t in (s.b2.wk, s.b2.wv))
        return n

    def dequant_row(s, r, n):
        """dequantized stored (K, V) [nkv, n, D] of row r from the set of its phase."""
        return (E.PKLayer97.deq_row(s, r, n) if s.phase[r] == 0 else s.b2.deq_row(r, n))

    @torch.no_grad()
    def requant_row(s, r, done):
        """KV4 -> KV2 of positions [0, done) of row r (done % 32 == 0)."""
        rows = slice(r * s.nkv, (r + 1) * s.nkv); b2 = s.b2; Hm = HP.hadamard(s.D, s.wk.device)
        for x in (b2.kc, b2.kx, b2.km, b2.vc, b2.vx, b2.vm): x[rows].zero_()
        o = 0
        while o < done:
            e = min(done, o + 4096)
            K = qunpack(s.kc[rows][:, :, o * 4 // 32:e * 4 // 32], s.kx[rows][:, :, o // G:e // G], s.km[rows][:, :, o // G:e // G], 4).transpose(1, 2)   # [nkv, e-o, D] BF16
            V = qunpack(s.vc[rows][:, o:e], s.vx[rows][:, o:e], s.vm[rows][:, o:e], 4)
            K4 = (K.contiguous().float() @ Hm.t()).to(torch.bfloat16); V4 = (V.contiguous().float() @ Hm.t()).to(torch.bfloat16)           # the fake path's stored values
            b2._put(rows, HP.rot(K4), HP.rot(V4), o, e); o = e


class PKSlicePG97(E.PKSlice97):
    def __init__(s, eng, Tmax):
        import arms as A
        s.e = eng; s.cache = A.make_cache(eng.model); s.lens = torch.zeros(MF, dtype=torch.long); s.done = {}
        s.items = [None] * MF; s.lin_init = False; s.graph = None
        s.Tcap = ((Tmax + 1023) // 1024) * 1024
        s.phase = [0] * MF; s.n0 = [0] * MF
        T4 = s.Tcap if eng.S >= eng.cap else min(s.Tcap, ((eng.p + eng.S + 2 * W + 1023) // 1024) * 1024)
        s.T4 = T4
        for i in eng.att: s.cache.layers[i] = PKLayerPG97(eng.nkv, eng.hd, T4, s.Tcap, eng.dev, s.phase, two=eng.S < eng.cap)
        s.done_dev = torch.zeros(MF, dtype=torch.long, device=eng.dev)
        s.phase_dev = torch.zeros(MF, dtype=torch.long, device=eng.dev)
        eng.__dict__.setdefault('_slices', []).append(s)

    def join(s, r, c1, L):
        assert L <= s.e.p, f'prompt {L} > reservation p {s.e.p}'
        s.phase[r] = 0; s.phase_dev[r] = 0; s.n0[r] = L
        for i in s.e.att:
            Ly = s.cache.layers[i]
            if Ly.b2 is not None:
                rows = slice(r * Ly.nkv, (r + 1) * Ly.nkv)
                for x in (Ly.b2.kc, Ly.b2.kx, Ly.b2.km, Ly.b2.vc, Ly.b2.vx, Ly.b2.vm): x[rows].zero_()
        super().join(r, c1, L)


class EnginePG97(E.EnginePKQ97):
    """s_switch = generated tokens at KV4 before the switch (s >= cap: never), p = prompt reservation, cap = generation cap."""
    slice_cls = PKSlicePG97

    def __init__(s, model, s_switch, p, cap, **kw):
        s.S, s.p, s.cap = int(s_switch), int(p), int(cap)
        assert s.S >= 32 or s.S >= s.cap
        super().__init__(model, kvb={-1: (4, 4)}, **kw)   # truthy placeholder (engine._target is 0 without kvb); replaced below
        s.kvb = {i: (4, 4) for i in s.att}; s.switch_log = []

    def _phase_attend(s, Ly, q, scaling, lens, done):
        A_, Hh, _, D = q.shape; nkv = Ly.nkv; R_ = Hh // nkv; Hm = HP.hadamard(D, q.device)
        qr = q[:, :, 0].float() @ Hm; ar = torch.arange(Ly.Tcap, device=q.device)
        qf = qr.reshape(-1, D).contiguous()
        sc = Q.qk3(qf, Ly.kc, Ly.kx, Ly.km, scaling, R_) if Ly.bk == 3 else HP.H_ext().qk_packed(qf, Ly.kc, Ly.kx, Ly.km, Ly.bk, G, float(scaling))
        sc = torch.where((ar[None] < done[:, None])[:, None], sc.view(MF, Hh, -1), float('-inf')).view(MF * Hh, -1)
        Tf = max(E.TREF, getattr(Ly, 'Tref', Ly.Tcap))      # E-0098 exec_7: invariant to Tmax
        if Tf > Ly.Tcap: sc = torch.cat([sc, torch.full((sc.shape[0], Tf - Ly.Tcap), float('-inf'), device=sc.device, dtype=sc.dtype)], -1)
        ws = (qr.view(MF, nkv, R_, D) @ Ly.wk.float().transpose(-1, -2)) * scaling
        j = torch.arange(W, device=q.device)
        wvalid = ((j[None] - done[:, None]) % W) <= (lens - done)[:, None]
        ws = torch.where(wvalid[:, None, None], ws, float('-inf')).reshape(MF * Hh, W)
        P = torch.softmax(torch.cat([sc, ws], -1), -1)
        part = (Q.pv3(P, Ly.vc, Ly.vx, Ly.vm, R_, Ly.Tcap // SPLIT_T) if Ly.bv == 3 else
                HP.H_ext().pv_packed(P, Ly.vc, Ly.vx, Ly.vm, Ly.bv, G, Ly.Tcap // SPLIT_T))
        if Tf > Ly.Tcap: part = torch.cat([part, torch.zeros((Tf // SPLIT_T - part.shape[0],) + tuple(part.shape[1:]), device=part.device, dtype=part.dtype)], 0)
        o = part.sum(0)
        return o.view(MF, nkv, R_, D) + P[:, Tf:].reshape(MF, nkv, R_, W) @ Ly.wv.float()

    def attend(s, module, q, k, v, scaling):
        sl = s._cur_slice; Ly = sl.cache.layers[module.layer_idx]; lens = s._cur_lens; done = s._cur_done
        act = [r for r in range(MF) if sl.items[r] is not None]
        has0 = any(sl.phase[r] == 0 for r in act) or not act; has1 = Ly.b2 is not None and any(sl.phase[r] == 1 for r in act)
        o = None
        if has0: o = s._phase_attend(Ly, q, scaling, lens, done)
        if has1:
            o2 = s._phase_attend(Ly.b2, q, scaling, lens, done)
            o = o2 if o is None else torch.where((sl.phase_dev == 1).view(MF, 1, 1, 1), o2, o)
        Hh, D = q.shape[1], q.shape[3]; Hm = HP.hadamard(D, q.device)
        return (o.reshape(MF, Hh, D) @ Hm.t()).to(q.dtype).unsqueeze(1)

    @torch.no_grad()
    def step(s, sl, toks):
        lg = super().step(sl, toks)
        for r in range(MF):
            if sl.items[r] is not None and sl.phase[r] == 0 and s.S < s.cap and int(sl.lens[r]) - sl.n0[r] >= s.S:
                d = sl.done[r]
                for i in s.att: sl.cache.layers[i].requant_row(r, d)
                sl.phase[r] = 1; sl.phase_dev[r] = 1; s.switch_log.append((r, int(sl.lens[r]), d))
        return lg
