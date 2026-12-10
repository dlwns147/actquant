"""E-0093 step 12 (Q-032): engine93sp3 = engine93sp2 (rule (a), kept-width storage) + two changes.

(1) Deferred ThinK mask. The mask of a row is decided at its FIRST K-group quantization, i.e. the moment the row holds 128
    tokens (prompt + generated), on the unrotated post-RoPE K / V as before (same search_tf5 pruner functions):
      - prompt n > R: at prefill, over K[:n-R] / V[:n-R] and the prompt's last-32 queries (unchanged from step 11);
      - prompt n == R: at prefill, over K[:128] / V[:128] (the whole first group; old_len n - R = 0 had no mask);
      - prompt n < R: the row stays in the BF16 sink / ring until it holds 128 tokens; at the decode step that feeds its
        128th token the 128 token ids (prompt + generated) are re-run through the model at batch 1 (same forward as prefill)
        and the mask is taken from that forward exactly as for a 128-token prompt. The re-run is used for the mask only;
        the stored K / V stay the decode-produced ring values. Same function in the fake path (fake93k3.py).
    Nothing quantized is read before the decision (kq_end = 0 and vq_end < SINK up to that step), so no prompt length is refused.
(2) 3-bit packing without waste: bit-plane split (llama.cpp Q3_K style). A run of codes is stored as a 2-bit plane (16 codes /
    int32, code & 3 at shift 2i) followed by a 1-bit plane (32 codes / int32, code >> 2 at shift i): 32 codes = exactly 3 words,
    word-aligned, decoded with shift / mask only. K (per channel, per 128-token block): 8 + 4 = 12 words (was 13, 10 per word).
    V (per token over Dv kept channels): ceil(Dv/16) + ceil(Dv/32) words. 2 / 4 / 8 bits unchanged (32 // b per word).
"""
import torch, triton, triton.language as tl
import engine93x as X, engine93s as S, engine93sp as SP, engine93sp2 as SP2
from engine93x import R, SINK, MF, CH, quant_codes, pack_words, _pad
from engine93s import _deq, _combine_s, BN, NW, NS
from engine93sp2 import bhad, qtok, deq_t, gat, wpwn


def wpk(b):
    """int32 words per (channel, 128-token block) of K codes."""
    return 12 if b == 3 else X.wpw(b)


def wpv(d, b):
    """int32 words per (token, kv head) of V codes over d kept channels."""
    return (-(-d // 16) + -(-d // 32)) if b == 3 else wpwn(d, b)


def pack3(q, n2, n1):
    """3-bit codes (..., L) int32 -> (..., n2 + n1) words: 2-bit plane (16 / word) then 1-bit plane (32 / word); zero-padded."""
    L = q.shape[-1]; lo = q & 3; hi = q >> 2
    lo = torch.cat([lo, lo.new_zeros(lo.shape[:-1] + (n2 * 16 - L,))], -1) if n2 * 16 > L else lo
    hi = torch.cat([hi, hi.new_zeros(hi.shape[:-1] + (n1 * 32 - L,))], -1) if n1 * 32 > L else hi
    s2 = torch.arange(0, 32, 2, device=q.device, dtype=torch.int32); s1 = torch.arange(0, 32, device=q.device, dtype=torch.int32)
    w2 = (lo.view(lo.shape[:-1] + (n2, 16)) << s2).sum(-1, dtype=torch.int32)
    w1 = (hi.view(hi.shape[:-1] + (n1, 32)) << s1).sum(-1, dtype=torch.int32)
    return torch.cat([w2, w1], -1)


def unpack3(w, L, n2):
    p = torch.arange(L, device=w.device)
    w2 = w[..., p // 16]; w1 = w[..., n2 + p // 32]
    return ((w2 >> (2 * (p % 16))) & 3) | (((w1 >> (p % 32)) & 1) << 2)


def unpack_words(w, b, L):
    """the 32 // b per word layout (engine93x pack_words) -> codes (..., L)."""
    p = torch.arange(L, device=w.device); pf = 32 // b
    return (w[..., p // pf] >> ((p % pf) * b)) & ((1 << b) - 1)


def packc(q, b, L):
    """codes (..., L) -> words in this engine's layout (L = 128 for a K block, Dv for a V token)."""
    return pack3(q, -(-L // 16), -(-L // 32)) if b == 3 else pack_words(q, b, wpwn(L, b))


def unpackc(w, b, L):
    return unpack3(w, L, -(-L // 16)) if b == 3 else unpack_words(w, b, L)


@triton.jit
def _attn_sk3(Q, QR, LENS, KQ, KS, KM, VQ, VS, VM, KSK, KRG, VSK, VRG, PM, PL, PA, NKV, TMAX, NCH, FK, scale,
              KB: tl.constexpr, KG: tl.constexpr, VB: tl.constexpr, VG: tl.constexpr, WPK: tl.constexpr, WPV: tl.constexpr,
              DK: tl.constexpr, DV: tl.constexpr, NGV: tl.constexpr, N2V: tl.constexpr, N1V: tl.constexpr,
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
            if KB == 3:                                                     # bit planes: 16 two-bit codes + 32 one-bit codes per word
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


def attn_decode_sk3(q, qr, lens, P, l, nch, ws, nkv=8, G=4):
    A, _, D = q.shape; TMAX = P['TMAX']; kb, kg, vb, vg, dk, dv = P['kb'][l], P['kg'][l], P['vb'][l], P['vg'][l], P['dk'][l], P['dv'][l]
    bn = 128 if 3 in (kb, vb) and kb != 8 else BN
    _attn_sk3[(A * nkv, nch)](q, qr, lens, P['Kq'][l], P['Ks'][l], P['Km'][l], P['Vq'][l], P['Vs'][l], P['Vm'][l], P['Ksk'][l], P['Krg'][l],
                              P['Vsk'][l], P['Vrg'][l], ws['PM'], ws['PL'], ws['PA'], nkv, TMAX, nch, P['fk'][l], D ** -0.5,
                              KB=kb, KG=kg, VB=vb, VG=vg, WPK=wpk(kb), WPV=wpv(dv, vb), DK=dk, DV=dv, NGV=-(-dv // vg),
                              N2V=-(-dv // 16), N1V=-(-dv // 32),
                              CH=CH, BN=bn, G=G, D=D, RK=R, RV=2 * R, SV=SINK, RES=R, num_warps=NW, num_stages=NS)
    _combine_s[(A * nkv,)](lens, ws['PM'], ws['PL'], ws['PA'], ws['OUT'], nkv, nch, CH=CH, G=G, D=D, num_warps=4)
    return ws['OUT']


class DeferMask:
    """the deferred-mask rule (1), shared by engine93sp3.Engine (packed) and fake93k3.Engine (fake). Mixed in FIRST."""
    def _init_defer(s):
        s.prune = bool(s.think and any(s.kpd + s.vpd)); s.dec = {}; s.hist = {}; s.dec_log = []

    @torch.no_grad()
    def _fwd(s, ids):
        kc = s.kc; keep = (kc.residual_length, kc.enable_think); qs = {}
        hk = [lay.self_attn.q_norm.register_forward_hook(lambda m_, i_, o_, l=l: qs.__setitem__(l, o_)) for l, lay in enumerate(s.layers)]
        kc.residual_length = 10 ** 9
        try:
            c = s.CV.make_kivi_cache(s.m.config)
            lg = s.m(torch.tensor([ids], device='cuda'), cache=c, use_cache=True, logits_to_keep=1).logits[:, -1]
        finally:
            kc.residual_length, kc.enable_think = keep
            for h in hk: h.remove()
        cat = lambda a, b: a if b is None else (b if a is None else torch.cat([a, b], 2))
        ks = [cat(c.key_states_quant_trans_cache[l], c.key_states_full_cache[l]) for l in range(s.nl)]
        vs = [cat(c.value_states_quant_cache[l], c.value_states_full_cache[l]) for l in range(s.nl)]
        assert all(c.key_states_quant_trans_cache[l] is None and c.value_states_quant_cache[l] is None for l in range(s.nl))
        return lg, ks, vs, qs

    def _set_masks(s, r, n, ks, vs, qs):
        """ThinK masks of row r from a forward over n >= R tokens: old part K[:n-R] (n > R) or K[:n] (n == R)."""
        no = n - R if n > R else n
        dm = torch.zeros(1, 1, device='cuda', dtype=torch.bfloat16); cos, sin = s.m.model.rotary_emb(dm, torch.arange(n, device='cuda')[None])
        for l in range(s.nl):
            if s.kpd[l] == 0 and s.vpd[l] == 0: continue
            k, v = ks[l], vs[l]; q = qs[l].transpose(1, 2); q, _ = s.rope(q, k, cos, sin); kold = k[:, :, :no]
            if s.kpd[l] > 0: s.km[l, r] = s.KC._think_key_pruner_query_driven(kold, q, pruning_dim=s.kpd[l])[1][0].to(s.km.dtype)
            if s.vpd[l] > 0: s.vm[l, r] = s.KC._think_value_pruner_attention_driven(v[:, :, :no], q, kold, pruning_dim=s.vpd[l])[1][0].to(s.vm.dtype)

    @torch.no_grad()
    def prefill(s, ids, r):
        n = len(ids); lg, ks, vs, qs = s._fwd(ids)
        s.km[:, r] = 1; s.vm[:, r] = 1
        if s.prune and n >= R: s._set_masks(r, n, ks, vs, qs)
        s.dec[r] = (not s.prune) or n >= R; s.hist[r] = None if s.dec[r] else list(ids)
        if hasattr(s, 'kpre'): s.kpre[r] = 0
        for l in range(s.nl): s._store_raw(l, r, ks[l][0], vs[l][0], n)
        return lg[0].float()

    def _decide(s, r):
        ids = s.hist[r]; assert len(ids) == R
        _, ks, vs, qs = s._fwd(ids); s._set_masks(r, R, ks, vs, qs); s.dec[r] = True; s.hist[r] = None; s.dec_log.append(r)

    @torch.no_grad()
    def step(s, toks, lens):
        dn = []
        if s.prune:
            for i, (t, n) in enumerate(zip(toks, lens)):
                if not s.dec.get(i, True):
                    s.hist[i].append(int(t)); assert len(s.hist[i]) == n + 1
                    if n + 1 == R: s._decide(i); s._after_decide_pre(i); dn.append(i)
        out = super().step(toks, lens)
        for i in dn: s._after_decide_post(i)
        return out

    def _after_decide_pre(s, r): pass
    def _after_decide_post(s, r): pass

    def move(s, src, dst, n):
        super().move(src, dst, n); s.dec[dst] = s.dec.get(src, True); s.hist[dst] = None if s.hist.get(src) is None else list(s.hist[src])


class Engine(DeferMask, SP2.Engine):
    """engine93sp2 + deferred mask + 3-bit bit-plane layout. Same API."""
    def __init__(s, model, mode='packed', graphs=True):
        super().__init__(model, mode, graphs); s._init_defer()

    def alloc(s, B, Tmax):
        S.Engine.alloc(s, B, Tmax)
        P = s.P; Bp = P['Kq'][0].shape[0]; T = s.Tmax; bf = dict(device='cuda', dtype=torch.bfloat16); i32 = dict(device='cuda', dtype=torch.int32)
        P['dk'], P['dv'] = list(s.dk), list(s.dv)
        for l in range(s.nl):
            dk, dv, kb, vb, kg, vg = s.dk[l], s.dv[l], P['kb'][l], P['vb'][l], P['kg'][l], P['vg'][l]
            P['Kq'][l] = torch.zeros(Bp, 8, dk, T // 128 * wpk(kb), **i32)
            P['Ks'][l] = torch.zeros(Bp, 8, dk, T // kg, **bf); P['Km'][l] = torch.zeros_like(P['Ks'][l])
            P['Vq'][l] = torch.zeros(Bp, 8, T, wpv(dv, vb), **i32)
            P['Vs'][l] = torch.zeros(Bp, 8, T, -(-dv // vg), **bf); P['Vm'][l] = torch.zeros_like(P['Vs'][l])
        s.Pl = [{k: P[k][l] for k in ('Kq', 'Ks', 'Km', 'Vq', 'Vs', 'Vm', 'Ksk', 'Krg', 'Vsk', 'Vrg')} for l in range(s.nl)]
        ar = torch.arange(128, device='cuda')
        s.ki = [ar[:d].repeat(Bp, 8, 1).contiguous() for d in s.dk]; s.vi = [ar[:d].repeat(Bp, 8, 1).contiguous() for d in s.dv]
        s.kpre = torch.zeros(Bp, device='cuda', dtype=torch.int32); s.dec = {}; s.hist = {}
        torch.cuda.empty_cache()

    def _set_idx(s, l, r):
        if s.dec.get(r, True): super()._set_idx(l, r)

    def _after_decide_pre(s, r):
        for l in range(s.nl): s._set_idx(l, r)                 # kept indices before the step that quantizes the first K group

    def _after_decide_post(s, r):
        P = s.P                                                 # fake: K[:f0] *= m at the first group, after the step's attention
        for l in range(s.nl): f = P['fk'][l]; P['Ksk'][l][r, :, :f] = P['Ksk'][l][r, :, :f] * s.km[l, r][:, None, :]

    def _packv(s, l, xk):
        code, sc, mn = qtok(xk @ s.HV[l], s.P['vg'][l], s.P['vb'][l])
        return packc(code, s.P['vb'][l], s.dv[l]), sc, mn

    def _qk_group(s, l, r, a, x):
        P = s.P; g, b = P['kg'][l], P['kb'][l]; f0 = 128 - x.shape[2]; nw = wpk(b)
        q, sc, mn = quant_codes((gat(x, s.ki[l][r:r + 1]) @ s.HK[l]).transpose(2, 3).contiguous(), g, b)
        if f0: q = torch.cat([q.new_zeros(q.shape[:-1] + (f0,)), q], -1)
        P['Kq'][l][r, :, :, a // 128 * nw:(a // 128 + 1) * nw] = packc(q, b, 128)[0]
        P['Ks'][l][r, :, :, (a + f0) // g:(a + 128) // g] = sc[0]; P['Km'][l][r, :, :, (a + f0) // g:(a + 128) // g] = mn[0]

    def k_codes(s, l, r, ke):
        """stored K codes of row r, positions [0, ke) (ke multiple of 128): (8, dk, ke)."""
        b = s.P['kb'][l]; nw = wpk(b); w = s.P['Kq'][l][r][:, :, :ke // 128 * nw]
        return unpackc(w.reshape(8, s.dk[l], ke // 128, nw), b, 128).reshape(8, s.dk[l], ke)

    def v_codes(s, l, r, p):
        """stored V codes of row r at positions p: (8, len(p), dv)."""
        return unpackc(s.P['Vq'][l][r][:, p], s.P['vb'][l], s.dv[l])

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
            qk = gat(q0.float().view(MF, 8, 4, 128), ki) @ s.HKf[l]
            qr = torch.nn.functional.pad(qk, (0, 128 - dk)).reshape(MF, 32, 128).contiguous()
            sl = {key: [None] * l + [Pl[key][r0:]] for key in Pl}
            O = attn_decode_sk3(q0.contiguous(), qr, ln32, dict(P, **sl), l, s.NCH, s.ws)
            oq = O[:, :, 1, :dv].reshape(MF, 8, 4, dv) @ s.HVf[l].T
            oqf = torch.zeros(MF, 8, 4, 128, device=dev).scatter_(-1, vi[:, :, None, :].expand(MF, 8, 4, dv), oq)
            o = (O[:, :, 0] + oqf.view(MF, 32, 128)).to(torch.bfloat16)
            x = x + at.o_proj(o.reshape(MF, 1, 4096)); x = x + lay.mlp(lay.post_attention_layernorm(x))
            xr = Pl['Vrg'][rows, :, vp % (2 * R)]
            ivp = vp.clamp_max(15); Pl['Vsk'][rows, :, ivp] = torch.where(((vp < SINK) & (ln >= R))[:, None, None], xr * vmr, Pl['Vsk'][rows, :, ivp])
            code, sc, mn = s._packv(l, torch.gather(xr, -1, vi))
            Pl['Vq'][rows, :, vp] = code; Pl['Vs'][rows, :, vp] = sc; Pl['Vm'][rows, :, vp] = mn
        return s.m.lm_head(s.m.model.norm(x))[:, 0].float()
