"""E-0093 step 11 (Q-031, rule (a) "rotate kept"): engine93sp2 = engine93sp with K / V codes stored at the KEPT width.

Rule (a), shared with the fake path fake93k.py (flag rot_kept=True):
 - masks: ThinK pruning decided at prefill on the UNROTATED post-RoPE K / V, exactly as engine93sp / search_tf5 (same pruner
   functions, same channels), per (row, kv head). kept index = the mask's nonzero channels, ascending.
 - rotation: block Hadamard over the kept count Dk (Dk = 128 - pruning_dim), blocks = the binary digits of Dk, largest first
   (112 = 64 + 32 + 16), each block the normalised Sylvester matrix. Dk = 128 (no pruning) gives the old 128-point H.
 - stored: codes of gather(x, kept) @ Hk, Dk wide. K: per-channel KIVI groups of kg tokens (as before). V: per-token groups of vg
   over the Dk rotated channels, the last group partial when vg does not divide Dk (e.g. 112 / 64 = 64 + 48).
 - read: Q gathers the same kept channels and gets the same rotation (q_k = gather(q, kept) @ Hk, zero-padded to 128 in the
   kernel's query tile); V output: o_q[:Dk] @ Hk^T scattered back to the kept channels, pruned channels output zero.
 - sink / ring parts unchanged from engine93sp: K sink (< fk) stored m * K when the prompt has a quantized region; ring raw; V sink
   positions m * V once they leave the ring.
 - n <= R: the fake rule makes no mask, so the row would need 128-wide storage in a Dk buffer. Not supported (assert); see report.
"""
import torch, triton, triton.language as tl
import engine93x as X, engine93s as S, engine93sp as SP
from engine93x import R, SINK, MF, CH, quant_codes, pack_words, _pad
from engine93s import _deq, _combine_s, BN, NW, NS


def bhad(n, dev='cuda', dtype=torch.float32):
    from model.kv_rotation import hadamard
    H = torch.zeros(n, n, device=dev, dtype=torch.float32); o = 0
    for j in range(7, -1, -1):
        b = 1 << j
        if n & b:
            H[o:o + b, o:o + b] = hadamard(b, dev, torch.float32); o += b
    return H.to(dtype)


def wpwn(d, b):
    return -(-d // (32 // b))


def qtok(x, g, b):
    """per-token quantization of the last dim in groups of g, last group partial. x (..., D) -> codes int32 (..., D), sc / mn (..., ng)."""
    D = x.shape[-1]; qs, ss, ms = [], [], []
    for a in range(0, D, g):
        y = x[..., a:min(a + g, D)]; L = y.shape[-1]
        q, sc, mn = quant_codes(y.reshape(-1, 1, 1, L), L, b)
        qs.append(q.view(y.shape)); ss.append(sc.view(y.shape[:-1] + (1,))); ms.append(mn.view(y.shape[:-1] + (1,)))
    return torch.cat(qs, -1), torch.cat(ss, -1), torch.cat(ms, -1)


def deq_t(code, sc, mn):
    return ((code.float() * sc.float()).to(torch.bfloat16).float() + mn.float()).to(torch.bfloat16)


def gat(x, idx):
    """x (..., 8, L, 128), idx (..., 8, Dk) -> (..., 8, L, Dk)."""
    return torch.gather(x, -1, idx.unsqueeze(-2).expand(*x.shape[:-1], idx.shape[-1]))


@triton.jit
def _attn_sk(Q, QR, LENS, KQ, KS, KM, VQ, VS, VM, KSK, KRG, VSK, VRG, PM, PL, PA, NKV, TMAX, NCH, FK, scale,
             KB: tl.constexpr, KG: tl.constexpr, VB: tl.constexpr, VG: tl.constexpr, WPK: tl.constexpr, WPV: tl.constexpr,
             DK: tl.constexpr, DV: tl.constexpr, NGV: tl.constexpr,
             CH: tl.constexpr, BN: tl.constexpr, G: tl.constexpr, D: tl.constexpr, RK: tl.constexpr, RV: tl.constexpr,
             SV: tl.constexpr, RES: tl.constexpr):
    bh = tl.program_id(0); c = tl.program_id(1); b = bh // NKV
    ln = tl.load(LENS + b); L = ln + 1; t_lo = c * CH
    if t_lo < L:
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
        t_hi = tl.minimum(t_lo + CH, L); bh64 = bh.to(tl.int64)
        KQb = KQ + bh64 * DK * ((TMAX // 128) * WPK); KSb = KS + bh64 * DK * (TMAX // KG); KMb = KM + bh64 * DK * (TMAX // KG)
        VQb = VQ + bh64 * TMAX * WPV; VSb = VS + bh64 * TMAX * NGV; VMb = VM + bh64 * TMAX * NGV
        krow = od[:, None] * ((TMAX // 128) * WPK); srow = od[:, None] * (TMAX // KG); kch = od[:, None] < DK; vch = od[None, :] < DV
        for t0 in range(t_lo, t_hi, BN):
            ot = t0 + tl.arange(0, BN); mt = ot < t_hi
            u_kq = mt & (ot >= FK) & (ot < kq_end)
            if BN % KPF == 0:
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
            if D % VPF == 0:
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


def attn_decode_sk(q, qr, lens, P, l, nch, ws, nkv=8, G=4):
    A, _, D = q.shape; TMAX = P['TMAX']; kb, kg, vb, vg, dk, dv = P['kb'][l], P['kg'][l], P['vb'][l], P['vg'][l], P['dk'][l], P['dv'][l]
    bn = 128 if 3 in (kb, vb) and kb != 8 else BN
    _attn_sk[(A * nkv, nch)](q, qr, lens, P['Kq'][l], P['Ks'][l], P['Km'][l], P['Vq'][l], P['Vs'][l], P['Vm'][l], P['Ksk'][l], P['Krg'][l],
                             P['Vsk'][l], P['Vrg'][l], ws['PM'], ws['PL'], ws['PA'], nkv, TMAX, nch, P['fk'][l], D ** -0.5,
                             KB=kb, KG=kg, VB=vb, VG=vg, WPK=X.wpw(kb), WPV=wpwn(dv, vb), DK=dk, DV=dv, NGV=-(-dv // vg),
                             CH=CH, BN=bn, G=G, D=D, RK=R, RV=2 * R, SV=SINK, RES=R, num_warps=NW, num_stages=NS)
    _combine_s[(A * nkv,)](lens, ws['PM'], ws['PL'], ws['PA'], ws['OUT'], nkv, nch, CH=CH, G=G, D=D, num_warps=4)
    return ws['OUT']


class Engine(SP.Engine):
    """engine93sp with rule (a): kept-width packed storage. Same API."""
    def __init__(s, model, mode='packed', graphs=True):
        super().__init__(model, mode, graphs)
        th = s.think
        s.dk = [128 - (p if th else 0) for p in s.kpd]; s.dv = [128 - (p if th else 0) for p in s.vpd]
        s.HK = [bhad(d, dtype=torch.bfloat16) for d in s.dk]; s.HV = [bhad(d, dtype=torch.bfloat16) for d in s.dv]
        s.HKf = [h.float() for h in s.HK]; s.HVf = [h.float() for h in s.HV]

    def alloc(s, B, Tmax):
        S.Engine.alloc(s, B, Tmax)                       # engine93x buffers (128 wide) -> replace the packed ones by kept-width ones
        P = s.P; Bp = P['Kq'][0].shape[0]; T = s.Tmax; bf = dict(device='cuda', dtype=torch.bfloat16); i32 = dict(device='cuda', dtype=torch.int32)
        P['dk'], P['dv'] = list(s.dk), list(s.dv)
        for l in range(s.nl):
            dk, dv, kb, vb, kg, vg = s.dk[l], s.dv[l], P['kb'][l], P['vb'][l], P['kg'][l], P['vg'][l]
            P['Kq'][l] = torch.zeros(Bp, 8, dk, T // 128 * X.wpw(kb), **i32)
            P['Ks'][l] = torch.zeros(Bp, 8, dk, T // kg, **bf); P['Km'][l] = torch.zeros_like(P['Ks'][l])
            P['Vq'][l] = torch.zeros(Bp, 8, T, wpwn(dv, vb), **i32)
            P['Vs'][l] = torch.zeros(Bp, 8, T, -(-dv // vg), **bf); P['Vm'][l] = torch.zeros_like(P['Vs'][l])
        s.Pl = [{k: P[k][l] for k in ('Kq', 'Ks', 'Km', 'Vq', 'Vs', 'Vm', 'Ksk', 'Krg', 'Vsk', 'Vrg')} for l in range(s.nl)]
        ar = torch.arange(128, device='cuda')
        s.ki = [ar[:d].repeat(Bp, 8, 1).contiguous() for d in s.dk]; s.vi = [ar[:d].repeat(Bp, 8, 1).contiguous() for d in s.dv]
        s.kpre = torch.zeros(Bp, device='cuda', dtype=torch.int32)
        torch.cuda.empty_cache()

    def kv_packed_bytes(s):
        """bytes of the packed-region buffers (codes + scales + mins) per token of Tmax, per row, and of the raw sink / ring buffers per row."""
        P = s.P; Bp = P['Kq'][0].shape[0]
        q = sum(P[k][l].numel() * P[k][l].element_size() for k in ('Kq', 'Ks', 'Km', 'Vq', 'Vs', 'Vm') for l in range(s.nl))
        r = sum(P[k][l].numel() * P[k][l].element_size() for k in ('Ksk', 'Krg', 'Vsk', 'Vrg') for l in range(s.nl))
        return dict(per_token=q / Bp / s.Tmax, raw_per_row=r / Bp, Tmax=s.Tmax)

    def free(s):
        s.ki = s.vi = None; super().free()

    def move(s, src, dst, n):
        super().move(src, dst, n)
        for l in range(s.nl): s.ki[l][dst] = s.ki[l][src]; s.vi[l][dst] = s.vi[l][src]

    @torch.no_grad()
    def prefill(s, ids, r):
        n = len(ids)
        assert not s.think or n > R or not any(s.kpd + s.vpd), f'rule (a): prompt n={n} <= R has no ThinK mask; kept-width storage cannot hold it'
        return super().prefill(ids, r)

    def _set_idx(s, l, r):
        nz = lambda m: torch.stack([torch.nonzero(m[h]).flatten() for h in range(8)])
        if s.dk[l] < 128: s.ki[l][r] = nz(s.km[l, r])
        if s.dv[l] < 128: s.vi[l][r] = nz(s.vm[l, r])

    def _store_raw(s, l, r, k, v, n):
        s._set_idx(l, r)
        P = s.P; f = P['fk'][l]; km = s.km[l, r][:, None, :]; vm = s.vm[l, r][:, None, :]; kq_end = (n // R) * R
        P['Ksk'][l][r, :, :min(f, n)] = k[:, :min(f, n)] * (km if kq_end > 0 else 1)
        for a in range(0, kq_end, R):
            f0 = f if a == 0 else 0; s._qk_group(l, r, a, k[None, :, a + f0:a + R])
        for t in range(kq_end, n): P['Krg'][l][r, :, t % R] = k[:, t]
        ns = min(SINK, n); nq = max(0, min(SINK, n - R))
        P['Vsk'][l][r, :, :ns] = v[:, :ns]; P['Vsk'][l][r, :, :nq] = v[:, :nq] * vm
        if n - R > SINK:
            code, sc, mn = s._packv(l, gat(v[None, :, SINK:n - R], s.vi[l][r:r + 1]))
            P['Vq'][l][r, :, SINK:n - R] = code[0]; P['Vs'][l][r, :, SINK:n - R] = sc[0]; P['Vm'][l][r, :, SINK:n - R] = mn[0]
        for t in range(max(0, n - 2 * R), n): P['Vrg'][l][r, :, t % (2 * R)] = v[:, t]

    def _packv(s, l, xk):
        """xk (..., Dv) gathered raw V -> packed codes of xk @ Hv, groups of vg (last partial)."""
        code, sc, mn = qtok(xk @ s.HV[l], s.P['vg'][l], s.P['vb'][l])
        return pack_words(code, s.P['vb'][l], wpwn(s.dv[l], s.P['vb'][l])), sc, mn

    def _qk_group(s, l, r, a, x):
        """x (1, 8, L, 128) raw K, L = 128 - f0: gather kept, rotate, per-channel codes along tokens."""
        P = s.P; g, b = P['kg'][l], P['kb'][l]; f0 = 128 - x.shape[2]; nw = X.wpw(b)
        q, sc, mn = quant_codes((gat(x, s.ki[l][r:r + 1]) @ s.HK[l]).transpose(2, 3).contiguous(), g, b)
        if f0: q = torch.cat([q.new_zeros(q.shape[:-1] + (f0,)), q], -1)
        P['Kq'][l][r, :, :, a // 128 * nw:(a // 128 + 1) * nw] = pack_words(q, b, nw)[0]
        P['Ks'][l][r, :, :, (a + f0) // g:(a + 128) // g] = sc[0]; P['Km'][l][r, :, :, (a + f0) // g:(a + 128) // g] = mn[0]

    def _body(s, r0, tok, ln):
        P = s.P; dev = 'cuda'; rows = torch.arange(r0, r0 + MF, device=dev); ln32 = ln.to(torch.int32)
        x = s.m.model.embed_tokens(tok[:, None]); cos, sin = s.m.model.rotary_emb(x, ln[:, None])
        vp = (ln - R).clamp_min(0)
        for l, lay in enumerate(s.layers):
            Pl = s.Pl[l]; at = lay.self_attn; h = lay.input_layernorm(x); f = P['fk'][l]; dk, dv = s.dk[l], s.dv[l]
            ki = s.ki[l][r0:r0 + MF]; vi = s.vi[l][r0:r0 + MF]; vmr = s.vm[l, r0:r0 + MF]
            q = at.q_norm(at.q_proj(h).view(MF, 1, 32, 128)).transpose(1, 2); k = at.k_norm(at.k_proj(h).view(MF, 1, 8, 128)).transpose(1, 2)
            v = at.v_proj(h).view(MF, 1, 8, 128); q, k = s.rope(q, k, cos, sin)
            Pl['Krg'][rows, :, ln % R] = k[:, :, 0]; Pl['Vrg'][rows, :, ln % (2 * R)] = v[:, 0]
            ik = ln.clamp_max(R - 1); Pl['Ksk'][rows, :, ik] = torch.where((ln < f)[:, None, None], k[:, :, 0], Pl['Ksk'][rows, :, ik])
            iv = ln.clamp_max(15); Pl['Vsk'][rows, :, iv] = torch.where((ln < SINK)[:, None, None], v[:, 0], Pl['Vsk'][rows, :, iv])
            q0 = q[:, :, 0]
            qk = gat(q0.float().view(MF, 8, 4, 128), ki) @ s.HKf[l]                       # (MF, 8, 4, dk) fp32
            qr = torch.nn.functional.pad(qk, (0, 128 - dk)).reshape(MF, 32, 128).contiguous()
            sl = {key: [None] * l + [Pl[key][r0:]] for key in Pl}
            O = attn_decode_sk(q0.contiguous(), qr, ln32, dict(P, **sl), l, s.NCH, s.ws)
            oq = O[:, :, 1, :dv].reshape(MF, 8, 4, dv) @ s.HVf[l].T                       # (MF, 8, 4, dv) un-rotated kept channels
            oqf = torch.zeros(MF, 8, 4, 128, device=dev).scatter_(-1, vi[:, :, None, :].expand(MF, 8, 4, dv), oq)
            o = (O[:, :, 0] + oqf.view(MF, 32, 128)).to(torch.bfloat16)
            x = x + at.o_proj(o.reshape(MF, 1, 4096)); x = x + lay.mlp(lay.post_attention_layernorm(x))
            xr = Pl['Vrg'][rows, :, vp % (2 * R)]                                         # (MF, 8, 128) raw V leaving the ring
            ivp = vp.clamp_max(15); Pl['Vsk'][rows, :, ivp] = torch.where(((vp < SINK) & (ln >= R))[:, None, None], xr * vmr, Pl['Vsk'][rows, :, ivp])
            code, sc, mn = s._packv(l, torch.gather(xr, -1, vi))
            Pl['Vq'][rows, :, vp] = code; Pl['Vs'][rows, :, vp] = sc; Pl['Vm'][rows, :, vp] = mn
        return s.m.lm_head(s.m.model.norm(x))[:, 0].float()
