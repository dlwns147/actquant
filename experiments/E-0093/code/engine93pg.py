"""E-0093 step 15 (Q-038): engine93pg = engine93sw + progressive KV (E-0089 prereg arm 6, the E-0094 arm-6 rival).

Schedule (per row): KV at the cfg's bits (W4 + KV4 for arm 6) for the first s generated tokens, then the row's whole packed cache is
re-quantized to KV2 and every later K group / V token is stored at 2 bits. Residual window (K ring 128, V ring 256, sinks) unchanged.

Re-quantization rule (the fake path's, fake93pg.py): the fake path holds the stored KV4 values in bf16, x4 = deq4 @ H^T (K: per
channel over each 128-token group; V: per token over the vg-channel groups; H the same block Hadamard). At the switch it quantizes
those values again with the same rule at 2 bits: codes2 = Q2(x4 @ H). The packed path rebuilds x4 from its KV4 codes with the same
bf16 arithmetic (deq_t, then @ H^T), then applies the same Q2(x4 @ H). Positions quantized after the switch (K groups that complete
later, V tokens that leave the ring later) are quantized from their raw values at 2 bits, as in the fake path.

Memory: one int32 arena per (layer, row) of max(words of the KV4 layout at capacity T4, words of the KV2 layout at capacity T2)
words, T4 = round128(p + s), T2 = round128(p + L). Both layouts (codes, bf16 scales, bf16 mins of K and V) are strided views of the
same arena, so the KV4 storage is reused by KV2 after the switch and the packed bytes per row are max(KV4(p + s), KV2(p + L)) up to
the 128-token rounding. Arena rows = B (not padded to the 32-row slice): pad rows of a slice mirror the slice's first row on every
arena write (same row, index and value, so duplicate writes are identical), and read row min(r, B - 1) (outputs discarded).

Batch invariance: the attention kernel runs twice per layer, once per phase (KV4 views at TMAX = T4, KV2 views at TMAX = T2); each
launch skips the rows of the other phase (read from a per-row phase tensor), so each row is computed by exactly one launch with
the same chunk / tile split as engine93sp3, whatever the other rows' phases. Row-wise writes of the V token use both layouts with
a per-row select (the inactive layout writes back its own old value). The switch itself is eager, per row, after the step.

Scope: no ThinK pruning (arm 6 is W4 + uniform KV); asserted. Prompt length <= p asserted (except bench mode, n0 set by the caller).
    ev, cfg, model, info = engine93sw.build('w4kv4', keep_fake=False)
    eng = engine93pg.Engine(model, s=12288, p=832, L=16384); eng.alloc(24)
"""
import torch, triton, triton.language as tl
import k93w4 as W
import engine93sw as SW, engine93sp3 as SP3
from engine93x import R, SINK, MF, CH, quant_codes, _pad
from engine93s import _deq, _combine_s, BN, NW, NS
from engine93sp2 import qtok, deq_t
from engine93sp3 import wpk, wpv, packc, unpackc


def r128(x):
    return -(-int(x) // 128) * 128


def layout(T, kb, vb, kg, vg, dk, dv):
    """word offsets (int32) of Kq, Ks, Km, Vq, Vs, Vm in one row of the arena for capacity T; returns (offsets, shapes, total words)."""
    sh = dict(Kq=(8, dk, T // 128 * wpk(kb)), Ks=(8, dk, T // kg), Km=(8, dk, T // kg),
              Vq=(8, T, wpv(dv, vb)), Vs=(8, T, -(-dv // vg)), Vm=(8, T, -(-dv // vg)))
    off, o = {}, 0
    for k in ('Kq', 'Ks', 'Km', 'Vq', 'Vs', 'Vm'):
        n = sh[k][0] * sh[k][1] * sh[k][2]
        if k[1] in 'sm': assert n % 2 == 0; n //= 2                    # bf16 pairs per word
        off[k] = o; o += n
    return off, sh, o


def kv_bytes_per_token(kb, vb, kg, vg, dk=128, dv=128):
    """packed bytes per token of one layer (= kvlayout.layer_bytes sum, no pruning)."""
    return 8 * (dk * (wpk(kb) * 4 / 128 + 4 / kg)) + 8 * (wpv(dv, vb) * 4 + -(-dv // vg) * 4)


@triton.jit
def _attn_pg(Q, QR, LENS, PH, PHASE, R0, NROW, KQ, KS, KM, VQ, VS, VM, RSKQ, RSKS, RSVQ, RSVS,
             KSK, KRG, VSK, VRG, PM, PL, PA, NKV, TMAX, NCH, FK, scale,
             KB: tl.constexpr, KG: tl.constexpr, VB: tl.constexpr, VG: tl.constexpr, WPK: tl.constexpr, WPV: tl.constexpr,
             DK: tl.constexpr, DV: tl.constexpr, NGV: tl.constexpr, N2V: tl.constexpr, N1V: tl.constexpr,
             CH: tl.constexpr, BN: tl.constexpr, G: tl.constexpr, D: tl.constexpr, RK: tl.constexpr, RV: tl.constexpr,
             SV: tl.constexpr, RES: tl.constexpr):
    """engine93sp3._attn_sk3 with (1) arena row strides RS* (row index min(R0 + b, NROW - 1)) and (2) a phase gate: the program
    runs only if PH[R0 + b] == PHASE. Everything else (tiles, masks, dots, partial layout) is the sp3 kernel line for line."""
    bh = tl.program_id(0); c = tl.program_id(1); b = bh // NKV; hh = bh % NKV
    ln = tl.load(LENS + b); L = ln + 1; t_lo = c * CH; ph = tl.load(PH + R0 + b)
    if (t_lo < L) & (ph == PHASE):
        KPF: tl.constexpr = 32 // KB; VPF: tl.constexpr = 32 // VB
        kq_end = (ln // RES) * RES; vq_end = ln - RES
        o16 = tl.arange(0, 16); od = tl.arange(0, D); blk = o16 // 4; g = o16 % 4
        qrow = (bh * G + g[:, None]) * D + od[None, :]
        q = tl.load(Q + qrow, mask=(blk[:, None] == 0) & (g[:, None] < G), other=0.).to(tl.float32)
        qr = tl.load(QR + qrow, mask=((blk[:, None] == 1) | (blk[:, None] == 2)) & (g[:, None] < G), other=0.)
        qr_hi = qr.to(tl.bfloat16).to(tl.float32)
        qa = tl.where(blk[:, None] == 0, q, tl.where(blk[:, None] == 1, qr_hi, qr - qr_hi)).to(tl.bfloat16)
        m = tl.full([4], float('-inf'), tl.float32); l = tl.zeros([4], tl.float32)
        acc = tl.zeros([4, D], tl.float32); accq = tl.zeros([4, D], tl.float32)
        t_hi = tl.minimum(t_lo + CH, L); bh64 = bh.to(tl.int64); h64 = hh.to(tl.int64)
        ar = tl.minimum(R0 + b, NROW - 1).to(tl.int64)
        KQb = KQ + ar * RSKQ + h64 * DK * ((TMAX // 128) * WPK)
        KSb = KS + ar * RSKS + h64 * DK * (TMAX // KG); KMb = KM + ar * RSKS + h64 * DK * (TMAX // KG)
        VQb = VQ + ar * RSVQ + h64 * TMAX * WPV
        VSb = VS + ar * RSVS + h64 * TMAX * NGV; VMb = VM + ar * RSVS + h64 * TMAX * NGV
        krow = od[:, None] * ((TMAX // 128) * WPK); srow = od[:, None] * (TMAX // KG); kch = od[:, None] < DK; vch = od[None, :] < DV
        for t0 in range(t_lo, t_hi, BN):
            ot = t0 + tl.arange(0, BN); mt = ot < t_hi
            u_kq = mt & (ot >= FK) & (ot < kq_end)
            if KB == 3:
                N2: tl.constexpr = BN // 16; N1: tl.constexpr = BN // 32
                kb0 = KQb + krow + (t0 // 128) * WPK
                i2 = tl.arange(0, N2); wt2 = t0 + i2 * 16; um2 = (wt2 + 16 > FK) & (wt2 < kq_end) & (wt2 < t_hi)
                w2 = tl.load(kb0 + (t0 % 128) // 16 + i2[None, :], mask=kch & um2[None, :], other=0)
                i1 = tl.arange(0, N1); wt1 = t0 + i1 * 32; um1 = (wt1 + 32 > FK) & (wt1 < kq_end) & (wt1 < t_hi)
                w1 = tl.load(kb0 + 8 + (t0 % 128) // 32 + i1[None, :], mask=kch & um1[None, :], other=0)
                c2 = tl.reshape((w2[:, :, None] >> (tl.arange(0, 16)[None, None, :] * 2)) & 3, [D, BN])
                c1 = tl.reshape((w1[:, :, None] >> tl.arange(0, 32)[None, None, :]) & 1, [D, BN])
                code = c2 | (c1 << 2)
            elif BN % KPF == 0:
                NWT: tl.constexpr = BN // KPF
                wi = tl.arange(0, NWT); wt = t0 + wi * KPF
                um = (wt >= FK) & (wt < kq_end) & (wt < t_hi)
                w = tl.load(KQb + krow + (t0 // 128) * WPK + (t0 % 128) // KPF + wi[None, :], mask=kch & um[None, :], other=0)
                code = tl.reshape((w[:, :, None] >> (tl.arange(0, KPF)[None, None, :] * KB)) & ((1 << KB) - 1), [D, BN])
            else:
                w = tl.load(KQb + krow + (ot[None, :] // 128) * WPK + (ot[None, :] % 128) // KPF, mask=kch & u_kq[None, :], other=0)
                code = (w >> (((ot[None, :] % 128) % KPF) * KB)) & ((1 << KB) - 1)
            if KG >= BN:
                so = srow + t0 // KG
                ktT = _deq(code, tl.load(KSb + so, mask=kch, other=0.), tl.load(KMb + so, mask=kch, other=0.))
            else:
                so = srow + ot[None, :] // KG
                ktT = _deq(code, tl.load(KSb + so, mask=kch & u_kq[None, :], other=0.), tl.load(KMb + so, mask=kch & u_kq[None, :], other=0.))
            if (t0 < FK) | (t0 + BN > kq_end):
                u_ks = mt & (ot < FK); u_kr = mt & (ot >= FK) & (ot >= kq_end)
                ks = tl.load(KSK + (bh64 * RK + ot[:, None]) * D + od[None, :], mask=u_ks[:, None], other=0.)
                kr = tl.load(KRG + (bh64 * RK + (ot[:, None] % RK)) * D + od[None, :], mask=u_kr[:, None], other=0.)
                ktT = tl.where(u_ks[None, :], tl.trans(ks), tl.where(u_kr[None, :], tl.trans(kr), ktT))
            S = tl.dot(qa, ktT)
            S3 = tl.reshape(S, [4, 4, BN])
            bi = tl.arange(0, 4)[:, None, None]
            s_fp = tl.sum(tl.where(bi == 0, S3, 0.), 0) * scale
            s_q = tl.sum(tl.where(bi == 1, S3, 0.), 0) + tl.sum(tl.where(bi == 2, S3, 0.), 0)
            s_q = s_q * scale
            s = tl.where(u_kq[None, :], s_q, s_fp)
            s = tl.where(mt[None, :], s, float('-inf'))
            u_vq = mt & (ot >= SV) & (ot < vq_end)
            if VB == 3:
                j2 = tl.arange(0, D // 16); j1 = tl.arange(0, D // 32)
                w2 = tl.load(VQb + ot[:, None] * WPV + j2[None, :], mask=u_vq[:, None] & (j2[None, :] < N2V), other=0)
                w1 = tl.load(VQb + ot[:, None] * WPV + N2V + j1[None, :], mask=u_vq[:, None] & (j1[None, :] < N1V), other=0)
                c2 = tl.reshape((w2[:, :, None] >> (tl.arange(0, 16)[None, None, :] * 2)) & 3, [BN, D])
                c1 = tl.reshape((w1[:, :, None] >> tl.arange(0, 32)[None, None, :]) & 1, [BN, D])
                code = c2 | (c1 << 2)
            elif D % VPF == 0:
                NWV: tl.constexpr = D // VPF
                wv = tl.arange(0, NWV)
                w = tl.load(VQb + ot[:, None] * WPV + wv[None, :], mask=u_vq[:, None] & (wv[None, :] < WPV), other=0)
                code = tl.reshape((w[:, :, None] >> (tl.arange(0, VPF)[None, None, :] * VB)) & ((1 << VB) - 1), [BN, D])
            else:
                w = tl.load(VQb + ot[:, None] * WPV + od[None, :] // VPF, mask=u_vq[:, None] & vch, other=0)
                code = (w >> ((od[None, :] % VPF) * VB)) & ((1 << VB) - 1)
            so = ot[:, None] * NGV + od[None, :] // VG
            vt = _deq(code, tl.load(VSb + so, mask=u_vq[:, None] & vch, other=0.), tl.load(VMb + so, mask=u_vq[:, None] & vch, other=0.))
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
            O = tl.dot(tl.reshape(P3, [16, BN]).to(tl.bfloat16), vt)
            O3 = tl.reshape(O, [4, 4, D])
            o_fp = tl.sum(tl.where(bi == 0, O3, 0.), 0) + tl.sum(tl.where(bi == 1, O3, 0.), 0)
            o_q = tl.sum(tl.where(bi == 2, O3, 0.), 0) + tl.sum(tl.where(bi == 3, O3, 0.), 0)
            acc = acc * al[:, None] + o_fp; accq = accq * al[:, None] + o_q; m = mn
        o4 = tl.arange(0, 4); o = (bh * NCH + c) * 4 + o4
        tl.store(PM + o, m); tl.store(PL + o, l)
        tl.store(PA + (o[:, None] * 2) * D + od[None, :], acc); tl.store(PA + (o[:, None] * 2 + 1) * D + od[None, :], accq)


class Engine(SW.Engine):
    """engine93sw + progressive KV. s: switch after s generated tokens (multiple of 128 by the schedule; any int >= 0 works);
    p: prompt reservation; L: generation cap. lo: bits after the switch (2)."""
    def __init__(s, model, s_switch, p, L, lo=2, graphs=True):
        super().__init__(model, 'packed', graphs)
        assert not s.prune, 'engine93pg: no ThinK pruning (arm 6 is W4 + uniform KV)'
        s.S, s.p, s.L, s.lo = int(s_switch), int(p), int(L), int(lo); s.bench = False

    # ---------------------------------------------------------------------------------------------------------------- buffers
    def alloc(s, B, Tmax=None):
        dev = 'cuda'; kc = s.kc; nl = s.nl
        s.Bu = s.B = B; Bp = -(-B // MF) * MF
        T2 = r128(Tmax if Tmax is not None else s.p + s.L); T4 = min(r128(s.p + s.S), T2)
        s.Tmax, s.T4, s.T2 = T2, T4, T2; s.NCH = -(-T2 // CH); s.G = {}; s.pool = None
        kb, vb = [int(x) for x in kc.k_bits], [int(x) for x in kc.v_bits]; kg, vg = [int(x) for x in kc.k_group_size], [int(x) for x in kc.v_group_size]
        bf = dict(device=dev, dtype=torch.bfloat16)
        P = dict(TMAX=T4, kb=kb, vb=vb, kg=kg, vg=vg, fk=[-(-SINK // g) * g for g in kg], dk=list(s.dk), dv=list(s.dv))
        Q = dict(TMAX=T2, kb=[s.lo] * nl, vb=[s.lo] * nl, kg=kg, vg=vg, fk=P['fk'], dk=list(s.dk), dv=list(s.dv))
        for k in ('Kq', 'Ks', 'Km', 'Vq', 'Vs', 'Vm'): P[k] = []; Q[k] = []
        s.A, s.Wrow, s.RS = [], [], []
        for l in range(nl):
            o4, sh4, n4 = layout(T4, kb[l], vb[l], kg[l], vg[l], s.dk[l], s.dv[l])
            o2, sh2, n2 = layout(T2, s.lo, s.lo, kg[l], vg[l], s.dk[l], s.dv[l])
            Wr = max(n4, n2); A = torch.zeros(B, Wr, device=dev, dtype=torch.int32); Ab = A.view(torch.bfloat16)
            for D_, off, sh in ((P, o4, sh4), (Q, o2, sh2)):
                for k in ('Kq', 'Ks', 'Km', 'Vq', 'Vs', 'Vm'):
                    a, b_, c_ = sh[k]
                    if k[1] == 'q':
                        D_[k].append(torch.as_strided(A, (B, a, b_, c_), (Wr, b_ * c_, c_, 1), off[k]))
                    else:
                        D_[k].append(torch.as_strided(Ab, (B, a, b_, c_), (2 * Wr, b_ * c_, c_, 1), 2 * off[k]))
            s.A.append(A); s.Wrow.append(Wr)
        P['Ksk'] = [torch.zeros(Bp, 8, R, 128, **bf) for _ in range(nl)]; P['Krg'] = [torch.zeros(Bp, 8, R, 128, **bf) for _ in range(nl)]
        P['Vsk'] = [torch.zeros(Bp, 8, 16, 128, **bf) for _ in range(nl)]; P['Vrg'] = [torch.zeros(Bp, 8, 2 * R, 128, **bf) for _ in range(nl)]
        s.P, s.Q = P, Q
        s.Pl = [{k: P[k][l] for k in ('Ksk', 'Krg', 'Vsk', 'Vrg')} for l in range(nl)]
        s.km = torch.ones(nl, Bp, 8, 128, **bf); s.vm = s.km.clone()
        ar = torch.arange(128, device=dev)
        s.ki = [ar[:d].repeat(Bp, 8, 1).contiguous() for d in s.dk]; s.vi = [ar[:d].repeat(Bp, 8, 1).contiguous() for d in s.dv]
        s.kpre = torch.zeros(Bp, device=dev, dtype=torch.int32); s.dec = {}; s.hist = {}
        s.ph = torch.zeros(Bp, device=dev, dtype=torch.int32); s.phh = [0] * Bp; s.n0 = [0] * Bp; s.switch_log = []
        torch.cuda.empty_cache()

    def free(s):
        s.A = s.P = s.Q = s.Pl = s.km = s.vm = s.ki = s.vi = s.kpre = s.ph = None; s.G = {}; s.pool = None; torch.cuda.empty_cache()

    def kv_packed_bytes(s):
        """arena bytes (packed KV of both phases, shared) per row, and the raw sink / ring bytes per (padded) row."""
        a = sum(x.numel() * 4 for x in s.A); Bp = s.P['Krg'][0].shape[0]
        r = sum(x.numel() * x.element_size() for k in ('Ksk', 'Krg', 'Vsk', 'Vrg') for x in s.P[k])
        return dict(arena_bytes=a, arena_per_row=a / s.Bu, raw_per_row=r / Bp, raw_rows=Bp, T4=s.T4, T2=s.T2, Wrow=list(s.Wrow))

    def formula_kv_per_row(s):
        """kvlayout bytes / token x tokens: KV4(p + s), KV2(p + L) and their max (the schedule's per-row KV term)."""
        kc = s.kc; k4 = sum(kv_bytes_per_token(int(a), int(b), int(g), int(h)) for a, b, g, h in zip(kc.k_bits, kc.v_bits, kc.k_group_size, kc.v_group_size))
        k2 = sum(kv_bytes_per_token(s.lo, s.lo, int(g), int(h)) for g, h in zip(kc.k_group_size, kc.v_group_size))
        a, b = k4 * (s.p + min(s.S, s.L)), k2 * (s.p + s.L)
        return dict(kv4_per_token=k4, kv2_per_token=k2, kv4_ps=a, kv2_pL=b, max=max(a, b))

    def _D(s, r):
        return s.P if s.phh[r] == 0 else s.Q

    # ------------------------------------------------------------------------------------------------------------- storage
    def _qk_group(s, l, r, a, x):
        """sp3._qk_group into the row's current layout."""
        D = s._D(r); g, b = D['kg'][l], D['kb'][l]; f0 = 128 - x.shape[2]; nw = wpk(b)
        q, sc, mn = quant_codes((x @ s.HK[l]).transpose(2, 3).contiguous(), g, b)          # no pruning: gather(x, all) = x
        if f0: q = torch.cat([q.new_zeros(q.shape[:-1] + (f0,)), q], -1)
        D['Kq'][l][r, :, :, a // 128 * nw:(a // 128 + 1) * nw] = packc(q, b, 128)[0]
        D['Ks'][l][r, :, :, (a + f0) // g:(a + 128) // g] = sc[0]; D['Km'][l][r, :, :, (a + f0) // g:(a + 128) // g] = mn[0]

    def _packv(s, l, xk, b=None):
        b = s.P['vb'][l] if b is None else b
        code, sc, mn = qtok(xk @ s.HV[l], s.P['vg'][l], b)
        return packc(code, b, s.dv[l]), sc, mn

    @torch.no_grad()
    def prefill(s, ids, r):
        n = len(ids); assert s.bench or n <= s.p, f'prompt {n} > reservation p {s.p}'
        s.ph[r] = 0; s.phh[r] = 0; s.n0[r] = n
        lg = super().prefill(ids, r)                                  # phase 0: _store_raw writes the KV4 views
        if s.S == 0 and s.S < s.L: s.requant(r, n)
        return lg

    @torch.no_grad()
    def requant(s, r, nlen):
        """switch row r (holding positions [0, nlen)) from the KV4 views to the KV2 views. Per layer: read every KV4 code and scale
        first, rebuild the fake path's bf16 values x4 = deq4 @ H^T, re-quantize Q2(x4 @ H), then write the KV2 views (they alias
        the KV4 bytes of the same arena row)."""
        assert s.phh[r] == 0
        P, Q = s.P, s.Q; ke = (nlen // R) * R; ve = nlen - R
        for l in range(s.nl):
            f, kg, vg, dk, dv = P['fk'][l], P['kg'][l], P['vg'][l], s.dk[l], s.dv[l]; HK, HV = s.HK[l], s.HV[l]
            kw = vw = None
            if ke > f:
                b4 = P['kb'][l]; c4 = unpackc(P['Kq'][l][r][:, :, :ke // 128 * wpk(b4)].reshape(8, dk, ke // 128, wpk(b4)), b4, 128).reshape(8, dk, ke)[:, :, f:]
                sc = P['Ks'][l][r][:, :, f // kg:ke // kg].repeat_interleave(kg, -1); mn = P['Km'][l][r][:, :, f // kg:ke // kg].repeat_interleave(kg, -1)
                x4 = deq_t(c4, sc, mn).transpose(1, 2) @ HK.T                                  # (8, ke - f, dk) = fake stored K
                q, sc2, mn2 = quant_codes((x4 @ HK).transpose(1, 2)[None].contiguous(), kg, s.lo)
                q = torch.cat([q.new_zeros(q.shape[:-1] + (f,)), q], -1)[0]                    # (8, dk, ke), [0, f) unused (sink)
                kw = (packc(q.reshape(8, dk, ke // 128, 128), s.lo, 128).reshape(8, dk, -1), sc2[0], mn2[0])
            if ve > SINK:
                b4 = P['vb'][l]; ng = -(-dv // vg); rep = torch.tensor([min(vg, dv - j * vg) for j in range(ng)], device='cuda')
                c4 = unpackc(P['Vq'][l][r][:, SINK:ve], b4, dv)
                x4 = deq_t(c4, P['Vs'][l][r][:, SINK:ve].repeat_interleave(rep, -1), P['Vm'][l][r][:, SINK:ve].repeat_interleave(rep, -1)) @ HV.T
                code, sc2, mn2 = qtok(x4 @ HV, vg, s.lo)
                vw = (packc(code, s.lo, dv), sc2, mn2)
            if kw is not None:
                Q['Kq'][l][r][:, :, :kw[0].shape[-1]] = kw[0]; Q['Ks'][l][r][:, :, f // kg:ke // kg] = kw[1]; Q['Km'][l][r][:, :, f // kg:ke // kg] = kw[2]
            if vw is not None:
                Q['Vq'][l][r][:, SINK:ve] = vw[0]; Q['Vs'][l][r][:, SINK:ve] = vw[1]; Q['Vm'][l][r][:, SINK:ve] = vw[2]
        s.phh[r] = 1; s.ph[r] = 1; s.switch_log.append((r, nlen))

    def move(s, src, dst, n):
        for k in ('Ksk', 'Krg', 'Vsk', 'Vrg'):
            for x in s.P[k]: x[dst] = x[src]
        for A in s.A: A[dst] = A[src]
        s.km[:, dst] = s.km[:, src]; s.vm[:, dst] = s.vm[:, src]; s.kpre[dst] = s.kpre[src]
        for l in range(s.nl): s.ki[l][dst] = s.ki[l][src]; s.vi[l][dst] = s.vi[l][src]
        s.ph[dst] = s.ph[src]; s.phh[dst] = s.phh[src]; s.n0[dst] = s.n0[src]
        s.dec[dst] = s.dec.get(src, True); s.hist[dst] = None if s.hist.get(src) is None else list(s.hist[src])

    # -------------------------------------------------------------------------------------------------------------- decode
    def _attn(s, q0, qr, ln32, l, r0):
        ws = s.ws; A_ = q0.shape[0]; D = 128; Pl = s.Pl[l]
        sl = {k: Pl[k][r0:] for k in Pl}
        for phase, V in ((0, s.P), (1, s.Q)):
            kb, kg, vb, vg, dk, dv = V['kb'][l], V['kg'][l], V['vb'][l], V['vg'][l], s.dk[l], s.dv[l]
            bn = 128 if 3 in (kb, vb) and kb != 8 else BN
            Kq, Ks, Vq, Vs = V['Kq'][l], V['Ks'][l], V['Vq'][l], V['Vs'][l]
            _attn_pg[(A_ * 8, s.NCH)](q0, qr, ln32, s.ph, phase, r0, s.Bu, Kq, Ks, V['Km'][l], Vq, Vs, V['Vm'][l],
                                      Kq.stride(0), Ks.stride(0), Vq.stride(0), Vs.stride(0),
                                      sl['Ksk'], sl['Krg'], sl['Vsk'], sl['Vrg'], ws['PM'], ws['PL'], ws['PA'], 8, V['TMAX'], s.NCH, V['fk'][l], D ** -0.5,
                                      KB=kb, KG=kg, VB=vb, VG=vg, WPK=wpk(kb), WPV=wpv(dv, vb), DK=dk, DV=dv, NGV=-(-dv // vg),
                                      N2V=-(-dv // 16), N1V=-(-dv // 32),
                                      CH=CH, BN=bn, G=4, D=D, RK=R, RV=2 * R, SV=SINK, RES=R, num_warps=NW, num_stages=NS)
        _combine_s[(A_ * 8,)](ln32, ws['PM'], ws['PL'], ws['PA'], ws['OUT'], 8, s.NCH, CH=CH, G=4, D=D, num_warps=4)
        return ws['OUT']

    def _body(s, r0, tok, ln):
        W.ON['decode'] = True
        try:
            return s._body_pg(r0, tok, ln)
        finally:
            W.ON['decode'] = False

    def _body_pg(s, r0, tok, ln):
        """engine93sp3._body (no pruning) with the two-phase attention and the per-row two-layout V write."""
        P, Q = s.P, s.Q; dev = 'cuda'; rows = torch.arange(r0, r0 + MF, device=dev); ln32 = ln.to(torch.int32)
        real = rows < s.Bu; gi = torch.where(real, torch.arange(MF, device=dev), 0)            # pad rows mirror the slice's first row
        arow = rows[gi]; is4 = (s.ph[r0:r0 + MF] == 0)[gi]
        x = s.m.model.embed_tokens(tok[:, None]); cos, sin = s.m.model.rotary_emb(x, ln[:, None])
        vp = (ln - R).clamp_min(0)
        vpg = vp[gi]; i4 = torch.where(is4, vpg, 0); i2 = torch.where(is4, 0, vpg)
        for l, lay in enumerate(s.layers):
            Pl = s.Pl[l]; at = lay.self_attn; h = lay.input_layernorm(x); f = P['fk'][l]; dk, dv = s.dk[l], s.dv[l]
            vi = s.vi[l][r0:r0 + MF]; vmr = s.vm[l, r0:r0 + MF]
            q = at.q_norm(at.q_proj(h).view(MF, 1, 32, 128)).transpose(1, 2); k = at.k_norm(at.k_proj(h).view(MF, 1, 8, 128)).transpose(1, 2)
            v = at.v_proj(h).view(MF, 1, 8, 128); q, k = s.rope(q, k, cos, sin)
            Pl['Krg'][rows, :, ln % R] = k[:, :, 0]; Pl['Vrg'][rows, :, ln % (2 * R)] = v[:, 0]
            ik = ln.clamp_max(R - 1); Pl['Ksk'][rows, :, ik] = torch.where((ln < f)[:, None, None], k[:, :, 0], Pl['Ksk'][rows, :, ik])
            iv = ln.clamp_max(15); Pl['Vsk'][rows, :, iv] = torch.where((ln < SINK)[:, None, None], v[:, 0], Pl['Vsk'][rows, :, iv])
            q0 = q[:, :, 0]
            qk = q0.float().view(MF, 8, 4, 128) @ s.HKf[l]
            qr = qk.reshape(MF, 32, 128).contiguous()
            O = s._attn(q0.contiguous(), qr, ln32, l, r0)
            oq = O[:, :, 1, :dv].reshape(MF, 8, 4, dv) @ s.HVf[l].T
            o = (O[:, :, 0] + oq.reshape(MF, 32, 128)).to(torch.bfloat16)
            x = x + at.o_proj(o.reshape(MF, 1, 4096)); x = x + lay.mlp(lay.post_attention_layernorm(x))
            xr = Pl['Vrg'][rows, :, vp % (2 * R)]
            ivp = vp.clamp_max(15); Pl['Vsk'][rows, :, ivp] = torch.where(((vp < SINK) & (ln >= R))[:, None, None], xr * vmr, Pl['Vsk'][rows, :, ivp])
            xk = torch.gather(xr, -1, vi)
            for V, b, idx, act in ((P, P['vb'][l], i4, is4), (Q, s.lo, i2, ~is4)):
                code, sc, mn = s._packv(l, xk, b)
                for key, val in (('Vq', code), ('Vs', sc), ('Vm', mn)):
                    T_ = V[key][l]; old = T_[arow, :, idx]
                    T_[arow, :, idx] = torch.where(act[:, None, None], val[gi], old)
        return s.m.lm_head(s.m.model.norm(x))[:, 0].float()

    def _step_s(s, toks, lens, r0):
        """engine93s._step_s without the warm-up backup of the KV buffers (every write of the body is idempotent for the same
        inputs: ring / sink writes of the step's own token, V codes from a ring slot the step does not write), then the eager
        K-group quantization into the row's current layout, then the switch of rows whose generated count reached s."""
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
                sm = torch.cuda.Stream(); sm.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(sm):
                    s._body(r0, st['tok'], st['ln'])
                torch.cuda.current_stream().wait_stream(sm)
                gr = torch.cuda.CUDAGraph()
                if s.pool is None: s.pool = torch.cuda.graph_pool_handle()
                with torch.cuda.graph(gr, pool=s.pool):
                    st['out'] = s._body(r0, st['tok'], st['ln'])
                st['g'] = gr; s.G[r0] = st
            st = s.G[r0]; st['tok'].copy_(tok); st['ln'].copy_(ln); st['g'].replay(); lg = st['out']
        P = s.P
        for i, n in enumerate(lens):
            r = r0 + i
            if (n + 1) % R == 0:
                a = n + 1 - R
                for l in range(s.nl):
                    f0 = P['fk'][l] if a == 0 else 0
                    s._qk_group(l, r, a, P['Krg'][l][r:r + 1, :, f0:R])
            if s.phh[r] == 0 and s.S < s.L and n + 1 - s.n0[r] >= s.S:
                s.requant(r, n + 1)
        return lg[:A].clone()
