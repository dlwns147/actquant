"""E-0093 step 10 (D-060): engine93sp = engine93s + ThinK channel pruning of K / V per layer, KIVI groups 32 / 64 / 128 per layer,
W widths per linear (dequantized bf16, from ev.sample(arch) as before). engine93s.py / engine93x.py stay untouched.

The fake rule it reproduces (search_tf5 model/tf5/attention.py:318-353, model/KIVICache.py fake class _update_prefill, engine85 decode):
 - masks: computed ONCE at prefill, only if n > R (old_len = n - R > 0), per (row, kv head) over the 128 RAW (unrotated) channels,
   from post-RoPE K[:n-R] and post-RoPE Q (last 32 query tokens): K = _think_key_pruner_query_driven, V =
   _think_value_pruner_attention_driven (uses the unpruned K). No mask (all ones) if n <= R or pruning_dim = 0.
 - K, prefill quantized region [0, kq0), kq0 = (n // R) * R:  K_st = m * ( deq(Q((m*K) H)) H^T ), sink part (< fk) = m * K raw.
 - K, groups quantized at decode:  K_st = deq(Q((m*K) H)) H^T   (engine85 decode: pre-mask only, no post-mask).
 - K ring (not yet quantized): raw, unmasked.
 - V quantized region (prefill and decode, incl. sink positions < SINK once they leave the ring): V_st = m * deq(Q((m*V) H)) H^T,
   sink part m * V raw. V ring: raw.
Packed equivalent (this file):
 - storage: codes of the rotated masked tensors, all 128 rotated channels. The Hadamard rotation spreads the zeroed channels over
   every rotated coordinate, so under the SAME rotation no rotated channel is zero and storing only the kept channels cannot equal
   the fake rule; K / V code storage stays 128 wide (pruning saves no KV memory in this rule; see report Step 10).
 - K scores: packed tiles in [fk, kq0) use the query (q*m) H (the post-mask moved to the query side: q . (m * x) = (q*m) . x);
   tiles at >= kq0 use q H. kq0 is a multiple of 128, every BN (64 / 128) tile lies wholly on one side. Sink K stored masked.
 - V: packed part output o_q H^T is multiplied by m (pruned V channels output zero for quantized tokens); sink V stored masked once
   the position is quantized (as fake); ring V raw.
 - groups: per-layer k_group_size / v_group_size (32 / 64 / 128) were already supported by engine93x / engine93s buffers and the
   kernel (KG < BN: per-token scale loads; VG < D: per-channel scale index); fk = ceil(SINK / kg) * kg as engine85."""
import torch, triton, triton.language as tl
import engine93x as X, engine93s as S
from engine93x import R, SINK, MF, CH, wpw, _pad
from engine93s import _deq, _combine_s, BN, NW, NS


@triton.jit
def _attn_sp(Q, QR, QMR, KPRE, LENS, KQ, KS, KM, VQ, VS, VM, KSK, KRG, VSK, VRG, PM, PL, PA, NKV, TMAX, NCH, FK, scale,
             KB: tl.constexpr, KG: tl.constexpr, VB: tl.constexpr, VG: tl.constexpr, WPK: tl.constexpr, WPV: tl.constexpr,
             CH: tl.constexpr, BN: tl.constexpr, G: tl.constexpr, D: tl.constexpr, RK: tl.constexpr, RV: tl.constexpr,
             SV: tl.constexpr, RES: tl.constexpr):
    bh = tl.program_id(0); c = tl.program_id(1); b = bh // NKV
    ln = tl.load(LENS + b); L = ln + 1; t_lo = c * CH
    if t_lo < L:
        KPF: tl.constexpr = 32 // KB; VPF: tl.constexpr = 32 // VB
        kq_end = (ln // RES) * RES; vq_end = ln - RES; kpre = tl.load(KPRE + b)
        o16 = tl.arange(0, 16); od = tl.arange(0, D); blk = o16 // 4; g = o16 % 4
        qrow = (bh * G + g[:, None]) * D + od[None, :]
        q = tl.load(Q + qrow, mask=(blk[:, None] == 0) & (g[:, None] < G), other=0.).to(tl.float32)
        mr = ((blk[:, None] == 1) | (blk[:, None] == 2)) & (g[:, None] < G)
        qr = tl.load(QR + qrow, mask=mr, other=0.); qr_hi = qr.to(tl.bfloat16).to(tl.float32)
        qa = tl.where(blk[:, None] == 0, q, tl.where(blk[:, None] == 1, qr_hi, qr - qr_hi)).to(tl.bfloat16)
        qm = tl.load(QMR + qrow, mask=mr, other=0.); qm_hi = qm.to(tl.bfloat16).to(tl.float32)
        qa_m = tl.where(blk[:, None] == 0, q, tl.where(blk[:, None] == 1, qm_hi, qm - qm_hi)).to(tl.bfloat16)
        m = tl.full([4], float('-inf'), tl.float32); l = tl.zeros([4], tl.float32)
        acc = tl.zeros([4, D], tl.float32); accq = tl.zeros([4, D], tl.float32)
        t_hi = tl.minimum(t_lo + CH, L); bh64 = bh.to(tl.int64)
        KQb = KQ + bh64 * D * ((TMAX // 128) * WPK); KSb = KS + bh64 * D * (TMAX // KG); KMb = KM + bh64 * D * (TMAX // KG)
        VQb = VQ + bh64 * TMAX * WPV; VSb = VS + bh64 * TMAX * (D // VG); VMb = VM + bh64 * TMAX * (D // VG)
        krow = od[:, None] * ((TMAX // 128) * WPK); srow = od[:, None] * (TMAX // KG)
        for t0 in range(t_lo, t_hi, BN):
            ot = t0 + tl.arange(0, BN); mt = ot < t_hi
            u_kq = mt & (ot >= FK) & (ot < kq_end)
            if BN % KPF == 0:
                NWT: tl.constexpr = BN // KPF
                wi = tl.arange(0, NWT); wt = t0 + wi * KPF
                um = (wt >= FK) & (wt < kq_end) & (wt < t_hi)
                w = tl.load(KQb + krow + (t0 // 128) * WPK + (t0 % 128) // KPF + wi[None, :], mask=um[None, :], other=0)
                code = tl.reshape((w[:, :, None] >> (tl.arange(0, KPF)[None, None, :] * KB)) & ((1 << KB) - 1), [D, BN])
            else:
                w = tl.load(KQb + krow + (ot[None, :] // 128) * WPK + (ot[None, :] % 128) // KPF, mask=u_kq[None, :], other=0)
                code = (w >> (((ot[None, :] % 128) % KPF) * KB)) & ((1 << KB) - 1)
            if KG >= BN:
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
            if t0 < kpre:                                                  # prefill-quantized tile: post-mask on the query side
                S = tl.dot(qa_m, ktT)
            else:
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
            O = tl.dot(tl.reshape(P3, [16, BN]).to(tl.bfloat16), vt)
            O3 = tl.reshape(O, [4, 4, D])
            o_fp = tl.sum(tl.where(bi == 0, O3, 0.), 0) + tl.sum(tl.where(bi == 1, O3, 0.), 0)
            o_q = tl.sum(tl.where(bi == 2, O3, 0.), 0) + tl.sum(tl.where(bi == 3, O3, 0.), 0)
            acc = acc * al[:, None] + o_fp; accq = accq * al[:, None] + o_q; m = mn
        o4 = tl.arange(0, 4); o = (bh * NCH + c) * 4 + o4
        tl.store(PM + o, m); tl.store(PL + o, l)
        tl.store(PA + (o[:, None] * 2) * D + od[None, :], acc); tl.store(PA + (o[:, None] * 2 + 1) * D + od[None, :], accq)


def attn_decode_sp(q, qr, qmr, kpre, lens, P, l, nch, ws, nkv=8, G=4):
    A, _, D = q.shape; TMAX = P['TMAX']; kb, kg, vb, vg = P['kb'][l], P['kg'][l], P['vb'][l], P['vg'][l]
    bn = 128 if 3 in (kb, vb) and kb != 8 else BN
    _attn_sp[(A * nkv, nch)](q, qr, qmr, kpre, lens, P['Kq'][l], P['Ks'][l], P['Km'][l], P['Vq'][l], P['Vs'][l], P['Vm'][l], P['Ksk'][l], P['Krg'][l],
                             P['Vsk'][l], P['Vrg'][l], ws['PM'], ws['PL'], ws['PA'], nkv, TMAX, nch, P['fk'][l], D ** -0.5,
                             KB=kb, KG=kg, VB=vb, VG=vg, WPK=wpw(kb), WPV=wpw(vb), CH=CH, BN=bn, G=G, D=D, RK=R, RV=2 * R, SV=SINK, RES=R,
                             num_warps=NW, num_stages=NS)
    _combine_s[(A * nkv,)](lens, ws['PM'], ws['PL'], ws['PA'], ws['OUT'], nkv, nch, CH=CH, G=G, D=D, num_warps=4)
    return ws['OUT']


class Engine(S.Engine):
    """engine93s + ThinK pruning (fake rule above) + per-layer groups. Same API."""
    def __init__(s, model, mode='packed', graphs=True):
        kc = model.config.kivi_config; th = getattr(kc, 'enable_think', False); kc.enable_think = False   # skip engine93x's no-pruning assert
        try:
            super().__init__(model, mode, graphs)
        finally:
            kc.enable_think = th
        s.think = bool(th); s.kpd = [int(x or 0) for x in kc.k_pruning_dim]; s.vpd = [int(x or 0) for x in kc.v_pruning_dim]
        assert all(int(g) in (32, 64, 128) for g in list(kc.k_group_size) + list(kc.v_group_size)), 'groups 32 / 64 / 128'

    def alloc(s, B, Tmax):
        super().alloc(B, Tmax); s.kpre = torch.zeros(s.km.shape[1], device='cuda', dtype=torch.int32)

    def free(s):
        s.kpre = None; super().free()

    def move(s, src, dst, n):
        super().move(src, dst, n); s.kpre[dst] = s.kpre[src]

    @torch.no_grad()
    def prefill(s, ids, r):
        n = len(ids); kc = s.kc; keep = (kc.residual_length, kc.enable_think); qs = {}
        hk = [lay.self_attn.q_norm.register_forward_hook(lambda m_, i_, o_, l=l: qs.__setitem__(l, o_)) for l, lay in enumerate(s.layers)]
        kc.residual_length = 10 ** 9
        try:
            c = s.CV.make_kivi_cache(s.m.config)
            lg = s.m(torch.tensor([ids], device='cuda'), cache=c, use_cache=True, logits_to_keep=1).logits[:, -1]
        finally:
            kc.residual_length, kc.enable_think = keep
            for h in hk: h.remove()
        cat = lambda a, b: a if b is None else (b if a is None else torch.cat([a, b], 2))
        dm = torch.zeros(1, 1, device='cuda', dtype=torch.bfloat16); cos, sin = s.m.model.rotary_emb(dm, torch.arange(n, device='cuda')[None])
        s.kpre[r] = 0
        for l in range(s.nl):
            k = cat(c.key_states_quant_trans_cache[l], c.key_states_full_cache[l]); v = cat(c.value_states_quant_cache[l], c.value_states_full_cache[l])
            assert k.shape[2] == v.shape[2] == n and c.key_states_quant_trans_cache[l] is None and c.value_states_quant_cache[l] is None
            s.km[l, r] = 1; s.vm[l, r] = 1
            if s.think and n > R and (s.kpd[l] > 0 or s.vpd[l] > 0):          # attention.py:329-353 (old_len = n - R > 0)
                q = qs[l].transpose(1, 2); q, _ = s.rope(q, k, cos, sin); kold = k[:, :, :n - R]
                if s.kpd[l] > 0:
                    s.km[l, r] = s.KC._think_key_pruner_query_driven(kold, q, pruning_dim=s.kpd[l])[1][0].to(s.km.dtype)
                if s.vpd[l] > 0:
                    s.vm[l, r] = s.KC._think_value_pruner_attention_driven(v[:, :, :n - R], q, kold, pruning_dim=s.vpd[l])[1][0].to(s.vm.dtype)
            s._store_raw(l, r, k[0], v[0], n)
        s.kpre[r] = (n // R) * R if (s.think and n > R) else 0
        return lg[0].float()

    def _store_raw(s, l, r, k, v, n):
        P = s.P; f = P['fk'][l]; km = s.km[l, r][:, None, :]; vm = s.vm[l, r][:, None, :]; kq_end = (n // R) * R
        P['Ksk'][l][r, :, :min(f, n)] = k[:, :min(f, n)] * (km if kq_end > 0 else 1)
        for a in range(0, kq_end, R):
            f0 = f if a == 0 else 0; s._qk_group(l, r, a, k[None, :, a + f0:a + R])
        for t in range(kq_end, n): P['Krg'][l][r, :, t % R] = k[:, t]
        ns = min(SINK, n); nq = max(0, min(SINK, n - R))
        P['Vsk'][l][r, :, :ns] = v[:, :ns]; P['Vsk'][l][r, :, :nq] = v[:, :nq] * vm
        if n - R > SINK:
            code, sc, mn = s._pack((v[None, :, SINK:n - R] * vm) @ s.H, P['vg'][l], P['vb'][l])
            P['Vq'][l][r, :, SINK:n - R] = code[0]; P['Vs'][l][r, :, SINK:n - R] = sc[0]; P['Vm'][l][r, :, SINK:n - R] = mn[0]
        for t in range(max(0, n - 2 * R), n): P['Vrg'][l][r, :, t % (2 * R)] = v[:, t]

    def _qk_group(s, l, r, a, x):
        super()._qk_group(l, r, a, x * s.km[l, r][None, :, None, :])

    def _body(s, r0, tok, ln):
        P = s.P; dev = 'cuda'; rows = torch.arange(r0, r0 + MF, device=dev); ln32 = ln.to(torch.int32)
        x = s.m.model.embed_tokens(tok[:, None]); cos, sin = s.m.model.rotary_emb(x, ln[:, None])
        vp = (ln - R).clamp_min(0); kpre = s.kpre[r0:r0 + MF]
        for l, lay in enumerate(s.layers):
            Pl = s.Pl[l]; at = lay.self_attn; h = lay.input_layernorm(x); f = P['fk'][l]
            kmh = s.km[l, r0:r0 + MF].repeat_interleave(4, 1); vmr = s.vm[l, r0:r0 + MF]
            q = at.q_norm(at.q_proj(h).view(MF, 1, 32, 128)).transpose(1, 2); k = at.k_norm(at.k_proj(h).view(MF, 1, 8, 128)).transpose(1, 2)
            v = at.v_proj(h).view(MF, 1, 8, 128); q, k = s.rope(q, k, cos, sin)
            Pl['Krg'][rows, :, ln % R] = k[:, :, 0]; Pl['Vrg'][rows, :, ln % (2 * R)] = v[:, 0]
            ik = ln.clamp_max(R - 1); Pl['Ksk'][rows, :, ik] = torch.where((ln < f)[:, None, None], k[:, :, 0], Pl['Ksk'][rows, :, ik])
            iv = ln.clamp_max(15); Pl['Vsk'][rows, :, iv] = torch.where((ln < SINK)[:, None, None], v[:, 0], Pl['Vsk'][rows, :, iv])
            q0 = q[:, :, 0]; qr = (q0.float().reshape(MF * 32, 128) @ s.Hf).view(MF, 32, 128)
            qmr = ((q0 * kmh).float().reshape(MF * 32, 128) @ s.Hf).view(MF, 32, 128)
            sl = {key: [None] * l + [Pl[key][r0:]] for key in Pl}
            O = attn_decode_sp(q0.contiguous(), qr, qmr, kpre, ln32, dict(P, **sl), l, s.NCH, s.ws)
            oq = (O[:, :, 1].reshape(MF * 32, 128) @ s.Hf.T).view(MF, 32, 128) * vmr.repeat_interleave(4, 1)
            o = (O[:, :, 0] + oq).to(torch.bfloat16)
            x = x + at.o_proj(o.reshape(MF, 1, 4096)); x = x + lay.mlp(lay.post_attention_layernorm(x))
            xm = Pl['Vrg'][rows, :, vp % (2 * R)] * vmr                      # V position leaving the ring: masked (fake: pre / post mask)
            ivp = vp.clamp_max(15); Pl['Vsk'][rows, :, ivp] = torch.where(((vp < SINK) & (ln >= R))[:, None, None], xm, Pl['Vsk'][rows, :, ivp])
            code, sc, mn = s._pack((xm[:, :, None] @ s.H).contiguous(), P['vg'][l], P['vb'][l])
            Pl['Vq'][rows, :, vp] = code[:, :, 0]; Pl['Vs'][rows, :, vp] = sc[:, :, 0]; Pl['Vm'][rows, :, vp] = mn[:, :, 0]
        return s.m.lm_head(s.m.model.norm(x))[:, 0].float()


def set_arch_kv(model, arch):
    """report helper: per-layer (bits, group) and pruning dims of the model's kivi_config."""
    kc = model.config.kivi_config
    return dict(kb=list(map(int, kc.k_bits)), vb=list(map(int, kc.v_bits)), kg=list(map(int, kc.k_group_size)), vg=list(map(int, kc.v_group_size)),
                kp=[int(x or 0) for x in kc.k_pruning_dim], vp=[int(x or 0) for x in kc.v_pruning_dim], think=bool(getattr(kc, 'enable_think', False)))
