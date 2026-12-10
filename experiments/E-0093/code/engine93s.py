"""E-0093 step 9: engine93s = engine93x packed mode made fast, keeping bitwise batch invariance.

Changes against engine93x (which stays untouched; other lanes import it):
 (b) attention: `_attn_s` (one CTA per (row, kv head, 512-token chunk at ABSOLUTE positions), as engine93x) but
     - tensor-core bf16 tl.dot with fp32 accumulation instead of IEEE fp32 FMA dots. Exactness kept by hi / lo splitting:
       one [16, D] query tile holds q (bf16, exact) | bf16_hi(qr) | bf16_lo(qr) | 0 (qr = q @ H in fp32), so ONE dot scores a
       mixed fp / packed key tile (the key tile is bf16 exact: raw bf16 K or _deq output); s_q = S_hi + S_lo.
       P @ V likewise: one [16, BN] tile = hi(p_fp) | lo(p_fp) | hi(p_q) | lo(p_q), one dot against the mixed V tile.
     - BN = 64 token tiles, fast path for tiles that are entirely packed (no sink / ring loads), partials stored for G = 4
       heads only (engine93x stored 16 padded rows).
     The split (chunks at fixed absolute positions, BN-token inner loop from the chunk start, sequential combine of the row's
     own chunks) depends only on the row, so batch invariance holds by construction. Results differ from engine93x in the
     last bits (accumulation order of the MMA); measured, not assumed (kunit93s.py, accept93s.py).
 (c) CUDA graphs: one captured decode step per 32-row slice (MF rows, attention over a fixed NCH = Tmax / CH grid; chunks beyond
     a row's length exit at once). Sink writes and the per-step V quantization run inside the graph on all MF rows (row-
     independent ops; positions a row does not use are never read). Only the K group quantization (a row reaching a
     multiple of 128) runs eagerly after the replay; that is legal because layer l's K group is read first at the next step.
 (d) weights stay dequantized bf16 (W4 fake on the AWQ table): a packed W4A16 GEMM would be a new kernel whose split-K / tile
     choice must be pinned to keep MF-row results fixed; not done in this call (see report)."""
import os
import torch, triton, triton.language as tl
import engine93x as X
from engine93x import R, SINK, MF, CH, wpw, _pad, quant_codes, pack_words

BN = int(os.environ.get('E93S_BN', 64)); NW = int(os.environ.get('E93S_NW', 4)); NS = int(os.environ.get('E93S_NS', 1))


@triton.jit
def _deq(code, s, mn):
    return ((code.to(tl.float32) * s.to(tl.float32)).to(tl.bfloat16).to(tl.float32) + mn.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _attn_s(Q, QR, LENS, KQ, KS, KM, VQ, VS, VM, KSK, KRG, VSK, VRG, PM, PL, PA, NKV, TMAX, NCH, FK, scale,
            KB: tl.constexpr, KG: tl.constexpr, VB: tl.constexpr, VG: tl.constexpr, WPK: tl.constexpr, WPV: tl.constexpr,
            CH: tl.constexpr, BN: tl.constexpr, G: tl.constexpr, D: tl.constexpr, RK: tl.constexpr, RV: tl.constexpr,
            SV: tl.constexpr, RES: tl.constexpr):
    bh = tl.program_id(0); c = tl.program_id(1); b = bh // NKV
    ln = tl.load(LENS + b); L = ln + 1; t_lo = c * CH
    if t_lo < L:
        KPF: tl.constexpr = 32 // KB; VPF: tl.constexpr = 32 // VB
        kq_end = (ln // RES) * RES; vq_end = ln - RES
        o16 = tl.arange(0, 16); od = tl.arange(0, D); blk = o16 // 4; g = o16 % 4
        # query tile: rows 0-3 q, 4-7 hi(qr), 8-11 lo(qr), 12-15 zero
        qrow = (bh * G + g[:, None]) * D + od[None, :]
        q = tl.load(Q + qrow, mask=(blk[:, None] == 0) & (g[:, None] < G), other=0.).to(tl.float32)
        qr = tl.load(QR + qrow, mask=((blk[:, None] == 1) | (blk[:, None] == 2)) & (g[:, None] < G), other=0.)
        qr_hi = qr.to(tl.bfloat16).to(tl.float32)
        qa = tl.where(blk[:, None] == 0, q, tl.where(blk[:, None] == 1, qr_hi, qr - qr_hi)).to(tl.bfloat16)
        m = tl.full([4], float('-inf'), tl.float32); l = tl.zeros([4], tl.float32)
        acc = tl.zeros([4, D], tl.float32); accq = tl.zeros([4, D], tl.float32)
        t_hi = tl.minimum(t_lo + CH, L); bh64 = bh.to(tl.int64)
        KQb = KQ + bh64 * D * ((TMAX // 128) * WPK); KSb = KS + bh64 * D * (TMAX // KG); KMb = KM + bh64 * D * (TMAX // KG)
        VQb = VQ + bh64 * TMAX * WPV; VSb = VS + bh64 * TMAX * (D // VG); VMb = VM + bh64 * TMAX * (D // VG)
        krow = od[:, None] * ((TMAX // 128) * WPK); srow = od[:, None] * (TMAX // KG)
        for t0 in range(t_lo, t_hi, BN):
            ot = t0 + tl.arange(0, BN); mt = ot < t_hi
            # ---- K tile [D, BN] (bf16, exact): packed [FK, kq_end) | sink (< FK) | ring (>= kq_end)
            u_kq = mt & (ot >= FK) & (ot < kq_end)
            if BN % KPF == 0:          # 2 / 4 / 8 bit: load whole words, unpack in registers
                NWT: tl.constexpr = BN // KPF
                wi = tl.arange(0, NWT); wt = t0 + wi * KPF                 # first token of each word
                um = (wt >= FK) & (wt < kq_end) & (wt < t_hi)
                w = tl.load(KQb + krow + (t0 // 128) * WPK + (t0 % 128) // KPF + wi[None, :], mask=um[None, :], other=0)
                code = tl.reshape((w[:, :, None] >> (tl.arange(0, KPF)[None, None, :] * KB)) & ((1 << KB) - 1), [D, BN])
            else:                      # 3 bit: per-token gather
                w = tl.load(KQb + krow + (ot[None, :] // 128) * WPK + (ot[None, :] % 128) // KPF, mask=u_kq[None, :], other=0)
                code = (w >> (((ot[None, :] % 128) % KPF) * KB)) & ((1 << KB) - 1)
            if KG >= BN:               # one scale group per channel in the tile
                so = srow + t0 // KG
                ktT = _deq(code, tl.load(KSb + so), tl.load(KMb + so))
            else:
                so = srow + ot[None, :] // KG
                ktT = _deq(code, tl.load(KSb + so, mask=u_kq[None, :], other=0.), tl.load(KMb + so, mask=u_kq[None, :], other=0.))
            if (t0 < FK) | (t0 + BN > kq_end):
                u_ks = mt & (ot < FK); u_kr = mt & (ot >= FK) & (ot >= kq_end)
                ks = tl.load(KSK + (bh64 * RK + ot[:, None]) * D + od[None, :], mask=u_ks[:, None], other=0.)
                kr = tl.load(KRG + (bh64 * RK + (ot[:, None] % RK)) * D + od[None, :], mask=u_kr[:, None], other=0.)
                ktT = tl.where(u_ks[None, :], tl.trans(ks), tl.where(u_kr[None, :], tl.trans(kr), ktT))
            S = tl.dot(qa, ktT)                                            # [16, BN] fp32
            S3 = tl.reshape(S, [4, 4, BN])
            bi = tl.arange(0, 4)[:, None, None]
            s_fp = tl.sum(tl.where(bi == 0, S3, 0.), 0) * scale
            s_q = tl.sum(tl.where(bi == 1, S3, 0.), 0) + tl.sum(tl.where(bi == 2, S3, 0.), 0)
            s_q = s_q * scale
            s = tl.where(u_kq[None, :], s_q, s_fp)
            s = tl.where(mt[None, :], s, float('-inf'))
            # ---- V tile: packed [SV, vq_end) | sink (< SV) | ring
            u_vq = mt & (ot >= SV) & (ot < vq_end)
            if D % VPF == 0:
                NWV: tl.constexpr = D // VPF
                w = tl.load(VQb + ot[:, None] * WPV + tl.arange(0, NWV)[None, :], mask=u_vq[:, None], other=0)
                code = tl.reshape((w[:, :, None] >> (tl.arange(0, VPF)[None, None, :] * VB)) & ((1 << VB) - 1), [BN, D])
            else:
                w = tl.load(VQb + ot[:, None] * WPV + od[None, :] // VPF, mask=u_vq[:, None], other=0)
                code = (w >> ((od[None, :] % VPF) * VB)) & ((1 << VB) - 1)
            if VG == D:
                so = ot[:, None] * (D // VG)
            else:
                so = ot[:, None] * (D // VG) + od[None, :] // VG
            vt = _deq(code, tl.load(VSb + so, mask=u_vq[:, None], other=0.), tl.load(VMb + so, mask=u_vq[:, None], other=0.))
            if (t0 < SV) | (t0 + BN > vq_end):
                u_vs = mt & (ot < SV); u_vr = mt & (ot >= SV) & (ot >= vq_end)
                vs = tl.load(VSK + (bh64 * 16 + ot[:, None]) * D + od[None, :], mask=u_vs[:, None], other=0.)
                vr = tl.load(VRG + (bh64 * RV + (ot[:, None] % RV)) * D + od[None, :], mask=u_vr[:, None], other=0.)
                vt = tl.where(u_vs[:, None], vs, tl.where(u_vr[:, None], vr, vt))
            mn = tl.maximum(m, tl.max(s, 1)); al = tl.exp(m - mn); p = tl.exp(s - mn[:, None])
            l = l * al + tl.sum(p, 1)
            pq = tl.where(u_vq[None, :], p, 0.); pf = tl.where(u_vq[None, :], 0., p)
            pq_hi = pq.to(tl.bfloat16).to(tl.float32); pf_hi = pf.to(tl.bfloat16).to(tl.float32)
            P3 = tl.where(bi == 0, pf_hi[None], tl.where(bi == 1, (pf - pf_hi)[None], tl.where(bi == 2, pq_hi[None], (pq - pq_hi)[None])))
            O = tl.dot(tl.reshape(P3, [16, BN]).to(tl.bfloat16), vt)        # [16, D] fp32
            O3 = tl.reshape(O, [4, 4, D])
            o_fp = tl.sum(tl.where(bi == 0, O3, 0.), 0) + tl.sum(tl.where(bi == 1, O3, 0.), 0)
            o_q = tl.sum(tl.where(bi == 2, O3, 0.), 0) + tl.sum(tl.where(bi == 3, O3, 0.), 0)
            acc = acc * al[:, None] + o_fp; accq = accq * al[:, None] + o_q; m = mn
        o4 = tl.arange(0, 4); o = (bh * NCH + c) * 4 + o4
        tl.store(PM + o, m); tl.store(PL + o, l)
        tl.store(PA + (o[:, None] * 2) * D + od[None, :], acc); tl.store(PA + (o[:, None] * 2 + 1) * D + od[None, :], accq)


@triton.jit
def _combine_s(LENS, PM, PL, PA, OUT, NKV, NCH, CH: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    """sequential combine of the row's own chunks; OUT (A, NKV*G, 2, D): [..., 0, :] fp part, [..., 1, :] packed (rotated) part."""
    bh = tl.program_id(0); b = bh // NKV
    n = (tl.load(LENS + b) + 1 + CH - 1) // CH
    o4 = tl.arange(0, 4); o2 = tl.arange(0, 2); od = tl.arange(0, D)
    M = tl.full([4], float('-inf'), tl.float32)
    for c in range(0, n):
        M = tl.maximum(M, tl.load(PM + (bh * NCH + c) * 4 + o4))
    den = tl.zeros([4], tl.float32); acc = tl.zeros([4, 2, D], tl.float32)
    for c in range(0, n):
        o = (bh * NCH + c) * 4 + o4; w = tl.exp(tl.load(PM + o) - M)
        den = den + w * tl.load(PL + o)
        acc = acc + w[:, None, None] * tl.load(PA + ((o[:, None, None] * 2 + o2[None, :, None]) * D + od[None, None, :]))
    res = acc / den[:, None, None]
    tl.store(OUT + ((bh * G + o4[:, None, None]) * 2 + o2[None, :, None]) * D + od[None, None, :], res, mask=o4[:, None, None] < G)


def attn_decode_s(q, qr, lens, P, l, nch, ws=None, nkv=8, G=4, num_warps=None, num_stages=None, bn=None):
    """q (A, 32, D) bf16, qr (A, 32, D) fp32, lens (A,) int32 -> (A, 32, 2, D) fp32 (fp part, packed rotated part)."""
    A, _, D = q.shape; TMAX = P['TMAX']
    if ws is None:
        ws = dict(PM=torch.empty(A * nkv, nch, 4, device=q.device), PL=torch.empty(A * nkv, nch, 4, device=q.device),
                  PA=torch.empty(A * nkv, nch, 4, 2, D, device=q.device), OUT=torch.empty(A, nkv * G, 2, D, device=q.device))
    kb, kg, vb, vg = P['kb'][l], P['kg'][l], P['vb'][l], P['vg'][l]
    num_warps = num_warps or NW; num_stages = num_stages or NS; bn = bn or (128 if 3 in (P['kb'][l], P['vb'][l]) and P['kb'][l] != 8 else BN)   # sweep93s_pairs: K8 at BN 128 spills (11 ms)
    globals()["LAST"] = _attn_s[(A * nkv, nch)](q, qr, lens, P['Kq'][l], P['Ks'][l], P['Km'][l], P['Vq'][l], P['Vs'][l], P['Vm'][l], P['Ksk'][l], P['Krg'][l],
                            P['Vsk'][l], P['Vrg'][l], ws['PM'], ws['PL'], ws['PA'], nkv, TMAX, nch, P['fk'][l], D ** -0.5,
                            KB=kb, KG=kg, VB=vb, VG=vg, WPK=wpw(kb), WPV=wpw(vb), CH=CH, BN=bn, G=G, D=D, RK=R, RV=2 * R, SV=SINK, RES=R,
                            num_warps=num_warps, num_stages=num_stages)
    _combine_s[(A * nkv,)](lens, ws['PM'], ws['PL'], ws['PA'], ws['OUT'], nkv, nch, CH=CH, G=G, D=D, num_warps=4)
    return ws['OUT']


class Engine(X.Engine):
    """packed mode only; same API as engine93x.Engine (alloc / prefill / move / step / choose / run)."""
    def __init__(s, model, mode='packed', graphs=True):
        assert mode == 'packed'
        super().__init__(model, mode='packed'); s.graphs = graphs; s.G = {}

    def alloc(s, B, Tmax):
        s.Bu = B; super().alloc(-(-B // MF) * MF, Tmax); s.B = B        # buffers for whole MF slices (pad rows write there)
        s.NCH = s.Tmax // CH; s.G = {}; s.pool = None
        P = s.P; s.Pl = [{k: P[k][l] for k in ('Kq', 'Ks', 'Km', 'Vq', 'Vs', 'Vm', 'Ksk', 'Krg', 'Vsk', 'Vrg')} for l in range(s.nl)]

    def free(s):
        s.G = {}; s.pool = None; s.Pl = None; super().free()

    def step(s, toks, lens):
        A = len(toks); outs = []
        for a0 in range(0, A, MF):
            outs.append(s._step_s(toks[a0:a0 + MF], lens[a0:a0 + MF], a0))
        return outs[0] if len(outs) == 1 else torch.cat(outs, 0)

    # ---- the captured body (all tensors static per slice)
    def _body(s, r0, tok, ln):
        P = s.P; dev = 'cuda'; rows = torch.arange(r0, r0 + MF, device=dev); ln32 = ln.to(torch.int32)
        x = s.m.model.embed_tokens(tok[:, None]); cos, sin = s.m.model.rotary_emb(x, ln[:, None])
        vp = (ln - R).clamp_min(0)                       # V position quantized this step (rows with vp < SINK: never read)
        for l, lay in enumerate(s.layers):
            Pl = s.Pl[l]; at = lay.self_attn; h = lay.input_layernorm(x); f = P['fk'][l]
            q = at.q_norm(at.q_proj(h).view(MF, 1, 32, 128)).transpose(1, 2); k = at.k_norm(at.k_proj(h).view(MF, 1, 8, 128)).transpose(1, 2)
            v = at.v_proj(h).view(MF, 1, 8, 128); q, k = s.rope(q, k, cos, sin)
            Pl['Krg'][rows, :, ln % R] = k[:, :, 0]; Pl['Vrg'][rows, :, ln % (2 * R)] = v[:, 0]
            ik = ln.clamp_max(R - 1); Pl['Ksk'][rows, :, ik] = torch.where((ln < f)[:, None, None], k[:, :, 0], Pl['Ksk'][rows, :, ik])
            iv = ln.clamp_max(15); Pl['Vsk'][rows, :, iv] = torch.where((ln < SINK)[:, None, None], v[:, 0], Pl['Vsk'][rows, :, iv])
            qf = q[:, :, 0].float(); qr = (qf.reshape(MF * 32, 128) @ s.Hf).view(MF, 32, 128)
            sl = {key: [None] * l + [Pl[key][r0:]] for key in Pl}
            if getattr(s, 'oldk', False):                     # attribution test only: engine93x's kernel inside the same body
                O = torch.stack(X.attn_decode_packed(q[:, :, 0], qr, ln32, dict(P, **sl), l, s.NCH), 2)
            else:
                O = attn_decode_s(q[:, :, 0].contiguous(), qr, ln32, dict(P, **sl), l, s.NCH, ws=s.ws)
            o = O[:, :, 0] + (O[:, :, 1].reshape(MF * 32, 128) @ s.Hf.T).view(MF, 32, 128)
            o = o.to(torch.bfloat16)
            x = x + at.o_proj(o.reshape(MF, 1, 4096)); x = x + lay.mlp(lay.post_attention_layernorm(x))
            xv = Pl['Vrg'][rows, :, vp % (2 * R)][:, :, None] @ s.H
            code, sc, mn = s._pack(xv.contiguous(), P['vg'][l], P['vb'][l])
            Pl['Vq'][rows, :, vp] = code[:, :, 0]; Pl['Vs'][rows, :, vp] = sc[:, :, 0]; Pl['Vm'][rows, :, vp] = mn[:, :, 0]
        return s.m.lm_head(s.m.model.norm(x))[:, 0].float()

    def _step_s(s, toks, lens, r0):
        A = len(toks); dev = 'cuda'
        if not hasattr(s, 'ws') or s.ws['NCH'] != s.NCH:
            s.ws = dict(NCH=s.NCH, PM=torch.empty(MF * 8, s.NCH, 4, device=dev), PL=torch.empty(MF * 8, s.NCH, 4, device=dev),
                        PA=torch.empty(MF * 8, s.NCH, 4, 2, 128, device=dev), OUT=torch.empty(MF, 32, 2, 128, device=dev))
        tok = _pad(torch.tensor(toks, device=dev), MF); ln = _pad(torch.tensor(lens, device=dev), MF)
        if not s.graphs:
            lg = s._body(r0, tok, ln)
        else:
            if r0 not in s.G:
                st = dict(tok=tok.clone(), ln=ln.clone())
                bk = {k: [x[r0:r0 + MF].clone() for x in s.P[k]] for k in ('Krg', 'Vrg', 'Ksk', 'Vsk', 'Vq', 'Vs', 'Vm')}
                sm = torch.cuda.Stream(); sm.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(sm):
                    s._body(r0, st['tok'], st['ln'])                # warm-up (Triton compile, cuBLAS handles)
                torch.cuda.current_stream().wait_stream(sm)
                for k, v in bk.items():                             # undo the warm-up's writes
                    for x, y in zip(s.P[k], v): x[r0:r0 + MF] = y
                gr = torch.cuda.CUDAGraph()
                if s.pool is None: s.pool = torch.cuda.graph_pool_handle()
                with torch.cuda.graph(gr, pool=s.pool):
                    st['out'] = s._body(r0, st['tok'], st['ln'])
                st['g'] = gr; s.G[r0] = st
            st = s.G[r0]; st['tok'].copy_(tok); st['ln'].copy_(ln); st['g'].replay(); lg = st['out']
        P = s.P
        for i, n in enumerate(lens):                                # K group quantization (eager, after the step)
            if (n + 1) % R == 0:
                r = r0 + i; a = n + 1 - R
                for l in range(s.nl):
                    f0 = P['fk'][l] if a == 0 else 0
                    s._qk_group(l, r, a, P['Krg'][l][r:r + 1, :, f0:R])
        return lg[:A].clone()
