"""E-0098 exec_2: engine97pg with a per-layer final width F_j in {2, 4} (A3p, the packed-engine realisation of a PM-KVQ pick).
F_j = 4: the layer stores KV4 for the whole run (one 4-bit set of capacity Tcap, no 2-bit set, never switches).
F_j = 2: the layer behaves as in engine97pg: a 4-bit set of capacity T4 (>= prompt reservation + s + margin), a 2-bit set of capacity Tcap, switch after s generated tokens of the row (non-aliased buffers, both charged).
All F_j = 2 must equal engine97pg (E-0097 arm 6) and all F_j = 4 must equal engine97 uniform KV4 bitwise (known answers, need a GPU: NOT run in exec_2; the kernels are the E-0080 CUDA / Triton ones).
engine97pg / engine97 are not edited; this file subclasses them."""
import torch
import hyb93hp as HP
import engine97 as E
import engine97pg as P
MF, W, G, SPLIT_T = HP.MF, HP.W, HP.G, HP.SPLIT_T


class PKLayerPG98(P.PKLayerPG97):
    def pack(s, r, d0, t):
        if s.b2 is None:
            assert t <= s.T4, f'4-bit set full: {t} > {s.T4}'
            return E.PKLayer97.pack(s, r, d0, t)
        return super().pack(r, d0, t)

    def dequant_row(s, r, n):
        return E.PKLayer97.deq_row(s, r, n) if (s.b2 is None or s.phase[r] == 0) else s.b2.deq_row(r, n)


class PKSlicePG98(P.PKSlicePG97):
    def __init__(s, eng, Tmax):
        import arms as A
        s.e = eng; s.cache = A.make_cache(eng.model); s.lens = torch.zeros(MF, dtype=torch.long); s.done = {}
        s.items = [None] * MF; s.lin_init = False; s.graph = None
        s.Tcap = ((Tmax + 1023) // 1024) * 1024
        s.phase = [0] * MF; s.n0 = [0] * MF
        T4 = s.Tcap if eng.S >= eng.cap else min(s.Tcap, ((eng.p + eng.S + 2 * W + 1023) // 1024) * 1024)
        s.T4 = T4
        for j, i in enumerate(eng.att):
            two = eng.S < eng.cap and eng.F[j] == 2
            s.cache.layers[i] = PKLayerPG98(eng.nkv, eng.hd, T4 if two else s.Tcap, s.Tcap, eng.dev, s.phase, two=two)
        s.done_dev = torch.zeros(MF, dtype=torch.long, device=eng.dev)
        s.phase_dev = torch.zeros(MF, dtype=torch.long, device=eng.dev)
        eng.__dict__.setdefault('_slices', []).append(s)


class EnginePG98(P.EnginePG97):
    slice_cls = PKSlicePG98

    def __init__(s, model, s_switch, p, cap, F, **kw):
        s.F = list(F)
        super().__init__(model, s_switch, p, cap, **kw)
        assert len(s.F) == len(s.att) and set(s.F) <= {2, 4}

    def attend(s, module, q, k, v, scaling):
        sl = s._cur_slice; Ly = sl.cache.layers[module.layer_idx]
        if Ly.b2 is None:                                     # a 4-bit-only layer: every row reads its 4-bit set
            o = s._phase_attend(Ly, q, scaling, s._cur_lens, s._cur_done); Hh, D = q.shape[1], q.shape[3]; Hm = HP.hadamard(D, q.device)
            return (o.reshape(MF, Hh, D) @ Hm.t()).to(q.dtype).unsqueeze(1)
        return super().attend(module, q, k, v, scaling)
