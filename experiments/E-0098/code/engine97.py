"""E-0097 exec_1: engine93hq with per-attention-layer K and V widths. kvb = {layer: (bk, bv)}, each in {2, 3, 4}.
Copy of engine93hq's PKLayerQ / PKSliceQ / EnginePKQ.attend with the layer's single width b split into bk (K codes) and bv (V codes);
the arithmetic of every width is the engine93hq one (E-0080 quant_pack for 2 / 4, bit planes for 3, same kernels). engine93hq / hyb93hp untouched.
A uniform kvb = {i: (b, b)} must equal engine93hq with kvb = {i: b} bitwise (known answer a)."""
import torch
import hyb93b as H
import hyb93hp as HP
import engine93hq as Q
from engine93hq import qpack, qunpack, qk3, pv3, unpack3, TRITON

MF, W, G, SPLIT_T = HP.MF, HP.W, HP.G, HP.SPLIT_T
TREF = 34816      # E-0098 exec_7: softmax length and split count of the packed attention are fixed (the production Tcap), whatever Tmax


class PKLayer97(HP.PKLayer):
    def __init__(s, nkv, D, Tcap, bk, bv, dev):
        assert bk in (2, 3, 4) and bv in (2, 3, 4) and Tcap % G == 0
        s.b = None; s.bk, s.bv, s.Tcap, s.nkv, s.D = bk, bv, Tcap, nkv, D; s.is_initialized = True; s.lens = None
        R_, bf = MF * nkv, torch.bfloat16
        s.kc = torch.zeros(R_, D, Tcap * bk // 32, dtype=torch.int32, device=dev)
        s.kx = torch.zeros(R_, D, Tcap // G, dtype=bf, device=dev); s.km = torch.zeros_like(s.kx)
        s.vc = torch.zeros(R_, Tcap, D * bv // 32, dtype=torch.int32, device=dev)
        s.vx = torch.zeros(R_, Tcap, D // G, dtype=bf, device=dev); s.vm = torch.zeros_like(s.vx)
        s.wk = torch.zeros(MF, nkv, W, D, dtype=bf, device=dev); s.wv = torch.zeros_like(s.wk)
        s.keys = s.values = None

    def pack(s, r, d0, t):
        pos = torch.arange(d0, t, device=s.wk.device) % W; rows = slice(r * s.nkv, (r + 1) * s.nkv)
        s._put(rows, s.wk[r][:, pos], s.wv[r][:, pos], d0, t)

    def _put(s, rows, K, V, o, e):
        bk, bv = s.bk, s.bv
        kc, kx, km = qpack(K.transpose(1, 2), bk)
        s.kc[rows, :, o * bk // 32:e * bk // 32] = kc; s.kx[rows, :, o // G:e // G] = kx; s.km[rows, :, o // G:e // G] = km
        vc, vx, vm = qpack(V, bv)
        s.vc[rows, o:e] = vc; s.vx[rows, o:e] = vx; s.vm[rows, o:e] = vm

    def deq_row(s, r, n):
        rows = slice(r * s.nkv, (r + 1) * s.nkv)
        K = qunpack(s.kc[rows], s.kx[rows], s.km[rows], s.bk).transpose(1, 2); V = qunpack(s.vc[rows], s.vx[rows], s.vm[rows], s.bv)
        return K[:, :n], V[:, :n]

    def nbytes(s):
        return sum(t.numel() * t.element_size() for t in (s.kc, s.kx, s.km, s.vc, s.vx, s.vm, s.wk, s.wv))


class PKSlice97(Q.PKSliceQ):
    def __init__(s, eng, Tmax):
        import arms as A
        s.e = eng; s.cache = A.make_cache(eng.model); s.lens = torch.zeros(MF, dtype=torch.long); s.done = {}
        s.items = [None] * MF; s.lin_init = False; s.graph = None
        s.Tcap = ((Tmax + 1023) // 1024) * 1024
        for i in eng.att: s.cache.layers[i] = PKLayer97(eng.nkv, eng.hd, s.Tcap, eng.kvb[i][0], eng.kvb[i][1], eng.dev)
        s.done_dev = torch.zeros(MF, dtype=torch.long, device=eng.dev)
        eng.__dict__.setdefault('_slices', []).append(s)

    def join(s, r, c1, L):
        t = s.e._target(L); ar = torch.arange(t, L)
        for i in s.e.att:
            Ly = s.cache.layers[i]; K, V = HP.rot(c1.layers[i].keys[0]), HP.rot(c1.layers[i].values[0])
            rows = slice(r * Ly.nkv, (r + 1) * Ly.nkv)
            for x in (Ly.kc, Ly.kx, Ly.km, Ly.vc, Ly.vx, Ly.vm): x[rows].zero_()
            Ly.wk[r].zero_(); Ly.wv[r].zero_()
            o = 0
            while o < t:
                e = min(t, o + 4096); Ly._put(rows, K[:, o:e], V[:, o:e], o, e); o = e
            Ly.wk[r][:, ar % W] = K[:, t:L]; Ly.wv[r][:, ar % W] = V[:, t:L]
        Q._join_rec(s, r, c1)
        s.lin_init = True; s.lens[r] = L; s.done[r] = t; s.graph = None


class EnginePKQ97(Q.EnginePKQ):
    slice_cls = PKSlice97

    def attend(s, module, q, k, v, scaling):
        Ly = s._cur_slice.cache.layers[module.layer_idx]
        A_, Hh, _, D = q.shape; nkv = Ly.nkv; R_ = Hh // nkv
        lens = s._cur_lens; done = s._cur_done; Hm = HP.hadamard(D, q.device)
        qr = q[:, :, 0].float() @ Hm
        ar = torch.arange(Ly.Tcap, device=q.device)
        if q.is_cuda:
            qf = qr.reshape(-1, D).contiguous()
            sc = qk3(qf, Ly.kc, Ly.kx, Ly.km, scaling, R_) if Ly.bk == 3 else HP.H_ext().qk_packed(qf, Ly.kc, Ly.kx, Ly.km, Ly.bk, G, float(scaling))
        else:
            Kd = HP.p80()['unpack'](Ly.kc, Ly.kx, Ly.km, Ly.bk).float() if Ly.bk != 3 else unpack3(Ly.kc, Ly.kx, Ly.km).float()
            sc = (qr.reshape(MF * nkv, R_, D) @ Kd).reshape(MF * Hh, -1) * scaling
        sc = torch.where((ar[None] < done[:, None])[:, None], sc.view(MF, Hh, -1), float('-inf')).view(MF * Hh, -1)
        ws = (qr.view(MF, nkv, R_, D) @ Ly.wk.float().transpose(-1, -2)) * scaling
        j = torch.arange(W, device=q.device)
        wvalid = ((j[None] - done[:, None]) % W) <= (lens - done)[:, None]
        ws = torch.where(wvalid[:, None, None], ws, float('-inf')).reshape(MF * Hh, W)
        Tf = max(TREF, Ly.Tcap)
        if Tf > Ly.Tcap: sc = torch.cat([sc, sc.new_full((sc.shape[0], Tf - Ly.Tcap), float('-inf'))], -1)
        P = torch.softmax(torch.cat([sc, ws], -1), -1)
        if q.is_cuda:
            part = (pv3(P, Ly.vc, Ly.vx, Ly.vm, R_, Ly.Tcap // SPLIT_T) if Ly.bv == 3 else
                    HP.H_ext().pv_packed(P, Ly.vc, Ly.vx, Ly.vm, Ly.bv, G, Ly.Tcap // SPLIT_T))
            if Tf > Ly.Tcap: part = torch.cat([part, part.new_zeros((Tf // SPLIT_T - part.shape[0],) + tuple(part.shape[1:]))], 0)
            o = part.sum(0)
        else:
            Vd = HP.p80()['unpack'](Ly.vc, Ly.vx, Ly.vm, Ly.bv).float() if Ly.bv != 3 else unpack3(Ly.vc, Ly.vx, Ly.vm).float()
            o = (P[:, :Ly.Tcap].reshape(MF * nkv, R_, -1) @ Vd).reshape(MF * Hh, D)
        o = o.view(MF, nkv, R_, D) + P[:, Tf:].reshape(MF, nkv, R_, W) @ Ly.wv.float()
        return (o.reshape(MF, Hh, D) @ Hm.t()).to(q.dtype).unsqueeze(1)


def mixed(att, ks, vs):
    """kvb dict for the attention layers `att` from K / V width lists."""
    return {i: (ks[j], vs[j]) for j, i in enumerate(att)}
