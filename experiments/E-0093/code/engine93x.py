"""E-0093 step 6 (engine93x = engine93 + per-layer mixed K / V bits {2,3,4,8} packed, 3-bit packing, fp-mode fix, forced tokens).
Packed layout (all bits): K codes packed along tokens inside each 128-token block: block j holds WPK = ceil(128 / (32 // KB)) int32
words, local position p -> word j*WPK + p // PF, shift (p % PF) * KB (PF = 32 // KB; 3-bit = HQQ-style 10 codes per int32, top 2 bits
unused). V codes packed along channels per token: WPV = ceil(128 / PF) words. For 2 / 4 / 8 bits this is bit-identical to engine93.

E-0093 step 5: batch-invariant fixed copy of E-0085's engine85 (dense Qwen3-8B, continuous batching, rows at own positions).

What changes against engine85 (which stays untouched; E-0085 / E-0089 jobs import it):
 (b) pad-free quantization: kept from engine85 (batch-1 prefill, every row stored from its own position 0, K groups and the V
     residual window counted in the row's own positions; no padding exists). The packed path keeps the same rule.
 (c) batch-invariant dense ops: every decode-step op (embedding, RMSNorm, q/k/v/o projections, MLP, final norm, lm_head,
     V fake-quant incl. its Hadamard matmul, sampler log-softmax) runs on a FIXED row count MF (rows padded with dummies; a
     batch above MF runs in MF-row slices), so cuBLAS / reduction kernels see one shape whatever the batch is.
 (attention) engine85's SDPA call (its key length T = round16(max(lens)+1) depends on the other rows) is replaced by a
     Triton split-KV decode kernel: row r's keys are cut into chunks at FIXED absolute positions [c*CH, (c+1)*CH) of the
     row's own length only, a fixed BN-token inner loop, fp32 (IEEE) dots and online softmax, and a combine kernel that
     reduces the row's own chunks in sequential order. Nothing in it depends on B, on the other rows or on T.
 (a) packed path: the same kernel structure reading KIVI-packed codes (K packed along tokens, V along channels; codes of the
     Hadamard-rotated K / V; dequantized with fake_quant's bf16 arithmetic bf16(bf16(code*scale)+mn)); the split is fixed
     by absolute position (a stronger form of "split from T only"). `pv_out_fixed` below is the drop-in T-only-split copy of
     quant.kivi_utils.packed_attn.pv_out for the HF packed path.
Modes: 'fp' (no quantization), 'fake' (engine85's fake-quant rule, bf16 buffers), 'packed' (real low-bit storage)."""
import json, os, time
import numpy as np, torch, triton, triton.language as tl
import torch.nn.functional as F
import engine85 as E85
IM_END, EOT, R, SINK = E85.IM_END, E85.EOT, E85.R, E85.SINK
arch_of, build_ev = E85.arch_of, E85.build_ev
MF = int(os.environ.get('E93_MF', 32))     # fixed row count of every dense decode op
CH = 512                                    # attention chunk (absolute positions)
BN = 32                                     # attention inner block


# ------------------------------------------------------------------------------------------------------------ kernels
@triton.jit
def _attn_bf16(Q, LENS, K, V, PM, PL, PA, NKV, TMAX, NCH, scale, CH: tl.constexpr, BN: tl.constexpr, G: tl.constexpr,
               D: tl.constexpr):
    bh = tl.program_id(0); c = tl.program_id(1); b = bh // NKV
    L = tl.load(LENS + b) + 1; t_lo = c * CH
    if t_lo < L:
        og = tl.arange(0, 16); od = tl.arange(0, D)
        q = tl.load(Q + (bh * G + og[:, None]) * D + od[None, :], mask=og[:, None] < G, other=0.).to(tl.float32)
        m = tl.full([16], float('-inf'), tl.float32); l = tl.zeros([16], tl.float32); acc = tl.zeros([16, D], tl.float32)
        t_hi = tl.minimum(t_lo + CH, L)
        for t0 in range(t_lo, t_hi, BN):
            ot = t0 + tl.arange(0, BN); mt = ot < t_hi
            off = (bh.to(tl.int64) * TMAX + ot[:, None]) * D + od[None, :]
            k = tl.load(K + off, mask=mt[:, None], other=0.).to(tl.float32)
            v = tl.load(V + off, mask=mt[:, None], other=0.).to(tl.float32)
            s = tl.dot(q, tl.trans(k), input_precision='ieee') * scale
            s = tl.where(mt[None, :], s, float('-inf'))
            mn = tl.maximum(m, tl.max(s, 1)); al = tl.exp(m - mn); p = tl.exp(s - mn[:, None])
            l = l * al + tl.sum(p, 1); acc = acc * al[:, None] + tl.dot(p, v, input_precision='ieee'); m = mn
        o = (bh * NCH + c) * 16 + og
        tl.store(PM + o, m); tl.store(PL + o, l); tl.store(PA + o[:, None] * D + od[None, :], acc)


@triton.jit
def _deq(code, s, mn):
    return ((code.to(tl.float32) * s.to(tl.float32)).to(tl.bfloat16).to(tl.float32) + mn.to(tl.float32)).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _attn_packed(Q, QR, LENS, KQ, KS, KM, VQ, VS, VM, KSK, KRG, VSK, VRG, PM, PL, PA, PAQ, NKV, TMAX, NCH, FK, scale,
                 KB: tl.constexpr, KG: tl.constexpr, VB: tl.constexpr, VG: tl.constexpr, WPK: tl.constexpr, WPV: tl.constexpr, CH: tl.constexpr, BN: tl.constexpr,
                 G: tl.constexpr, D: tl.constexpr, RK: tl.constexpr, RV: tl.constexpr, SV: tl.constexpr, RES: tl.constexpr):
    bh = tl.program_id(0); c = tl.program_id(1); b = bh // NKV
    ln = tl.load(LENS + b); L = ln + 1; t_lo = c * CH
    if t_lo < L:
        KPF: tl.constexpr = 32 // KB; VPF: tl.constexpr = 32 // VB
        kq_end = (ln // RES) * RES; vq_end = ln - RES
        og = tl.arange(0, 16); od = tl.arange(0, D)
        qo = (bh * G + og[:, None]) * D + od[None, :]
        q = tl.load(Q + qo, mask=og[:, None] < G, other=0.).to(tl.float32)
        qr = tl.load(QR + qo, mask=og[:, None] < G, other=0.).to(tl.float32)
        m = tl.full([16], float('-inf'), tl.float32); l = tl.zeros([16], tl.float32)
        acc = tl.zeros([16, D], tl.float32); accq = tl.zeros([16, D], tl.float32)
        t_hi = tl.minimum(t_lo + CH, L); bh64 = bh.to(tl.int64)
        for t0 in range(t_lo, t_hi, BN):
            ot = t0 + tl.arange(0, BN); mt = ot < t_hi
            # ---- K: sink (t < FK) | packed [FK, kq_end) | ring (>= kq_end)
            u_ks = mt & (ot < FK); u_kq = mt & (ot >= FK) & (ot < kq_end); u_kr = mt & (ot >= FK) & (ot >= kq_end)
            kfp = tl.load(KSK + (bh64 * RK + ot[:, None]) * D + od[None, :], mask=u_ks[:, None], other=0.).to(tl.float32)
            kfp = tl.where(u_kr[:, None], tl.load(KRG + (bh64 * RK + (ot[:, None] % RK)) * D + od[None, :], mask=u_kr[:, None], other=0.).to(tl.float32), kfp)
            w = tl.load(KQ + (bh64 * D + od[None, :]) * ((TMAX // 128) * WPK) + (ot[:, None] // 128) * WPK + (ot[:, None] % 128) // KPF, mask=u_kq[:, None], other=0)
            code = (w >> (((ot[:, None] % 128) % KPF) * KB)) & ((1 << KB) - 1)
            so = (bh64 * D + od[None, :]) * (TMAX // KG) + ot[:, None] // KG
            kq = _deq(code, tl.load(KS + so, mask=u_kq[:, None], other=0.), tl.load(KM + so, mask=u_kq[:, None], other=0.))
            s_fp = tl.dot(q, tl.trans(kfp), input_precision='ieee') * scale
            s_q = tl.dot(qr, tl.trans(kq), input_precision='ieee') * scale
            s = tl.where(u_kq[None, :], s_q, s_fp)
            s = tl.where(mt[None, :], s, float('-inf'))
            # ---- V: sink (t < SV) | packed [SV, vq_end) | ring
            u_vs = mt & (ot < SV); u_vq = mt & (ot >= SV) & (ot < vq_end); u_vr = mt & (ot >= SV) & (ot >= vq_end)
            vfp = tl.load(VSK + (bh64 * 16 + ot[:, None]) * D + od[None, :], mask=u_vs[:, None], other=0.).to(tl.float32)
            vfp = tl.where(u_vr[:, None], tl.load(VRG + (bh64 * RV + (ot[:, None] % RV)) * D + od[None, :], mask=u_vr[:, None], other=0.).to(tl.float32), vfp)
            row = bh64 * TMAX + ot[:, None]
            w = tl.load(VQ + row * WPV + od[None, :] // VPF, mask=u_vq[:, None], other=0)
            code = (w >> ((od[None, :] % VPF) * VB)) & ((1 << VB) - 1)
            so = row * (D // VG) + od[None, :] // VG
            vq = _deq(code, tl.load(VS + so, mask=u_vq[:, None], other=0.), tl.load(VM + so, mask=u_vq[:, None], other=0.))
            mn = tl.maximum(m, tl.max(s, 1)); al = tl.exp(m - mn); p = tl.exp(s - mn[:, None])
            l = l * al + tl.sum(p, 1)
            acc = acc * al[:, None] + tl.dot(tl.where(u_vq[None, :], 0., p), vfp, input_precision='ieee')
            accq = accq * al[:, None] + tl.dot(tl.where(u_vq[None, :], p, 0.), vq, input_precision='ieee')
            m = mn
        o = (bh * NCH + c) * 16 + og
        tl.store(PM + o, m); tl.store(PL + o, l)
        tl.store(PA + o[:, None] * D + od[None, :], acc); tl.store(PAQ + o[:, None] * D + od[None, :], accq)


@triton.jit
def _combine(LENS, PM, PL, PA, OUT, NKV, NCH, CH: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    bh = tl.program_id(0); b = bh // NKV
    n = (tl.load(LENS + b) + 1 + CH - 1) // CH
    og = tl.arange(0, 16); od = tl.arange(0, D)
    M = tl.full([16], float('-inf'), tl.float32)
    for c in range(0, n):
        M = tl.maximum(M, tl.load(PM + (bh * NCH + c) * 16 + og))
    den = tl.zeros([16], tl.float32); acc = tl.zeros([16, D], tl.float32)
    for c in range(0, n):
        o = (bh * NCH + c) * 16 + og; w = tl.exp(tl.load(PM + o) - M)
        den = den + w * tl.load(PL + o); acc = acc + w[:, None] * tl.load(PA + o[:, None] * D + od[None, :])
    res = acc / den[:, None]
    tl.store(OUT + (bh * G + og[:, None]) * D + od[None, :], res, mask=og[:, None] < G)


def attn_decode(q, lens, K, V, nch, nkv=8, G=4):
    """q (A, nkv*G, D) bf16; lens (A,) int32 = current position of each row; K / V (>=A, nkv, TMAX, D) bf16 -> fp32 (A, nkv*G, D)."""
    A, _, D = q.shape; TMAX = K.shape[2]
    PM = torch.empty(A * nkv, nch, 16, device=q.device); PL = torch.empty_like(PM); PA = torch.empty(A * nkv, nch, 16, D, device=q.device)
    _attn_bf16[(A * nkv, nch)](q.contiguous(), lens, K, V, PM, PL, PA, nkv, TMAX, nch, D ** -0.5, CH=CH, BN=BN, G=G, D=D, num_warps=4)
    out = torch.empty(A, nkv * G, D, device=q.device)
    _combine[(A * nkv,)](lens, PM, PL, PA, out, nkv, nch, CH=CH, G=G, D=D, num_warps=4)
    return out


def attn_decode_packed(q, qr, lens, P, l, nch, nkv=8, G=4):
    A, _, D = q.shape; TMAX = P['TMAX']
    PM = torch.empty(A * nkv, nch, 16, device=q.device); PL = torch.empty_like(PM)
    PA = torch.empty(A * nkv, nch, 16, D, device=q.device); PAQ = torch.empty_like(PA)
    kb, kg, vb, vg = P['kb'][l], P['kg'][l], P['vb'][l], P['vg'][l]
    _attn_packed[(A * nkv, nch)](q.contiguous(), qr.contiguous(), lens, P['Kq'][l], P['Ks'][l], P['Km'][l], P['Vq'][l], P['Vs'][l], P['Vm'][l],
                                 P['Ksk'][l], P['Krg'][l], P['Vsk'][l], P['Vrg'][l], PM, PL, PA, PAQ, nkv, TMAX, nch, P['fk'][l], D ** -0.5,
                                 KB=kb, KG=kg, VB=vb, VG=vg, WPK=wpw(kb), WPV=wpw(vb), CH=CH, BN=BN, G=G, D=D, RK=R, RV=2 * R, SV=SINK, RES=R, num_warps=4, num_stages=1)
    out = torch.empty(A, nkv * G, D, device=q.device); outq = torch.empty_like(out)
    _combine[(A * nkv,)](lens, PM, PL, PA, out, nkv, nch, CH=CH, G=G, D=D, num_warps=4)
    _combine[(A * nkv,)](lens, PM, PL, PAQ, outq, nkv, nch, CH=CH, G=G, D=D, num_warps=4)
    return out, outq


def wpw(b):
    return -(-128 // (32 // b))


def quant_codes(x, g, b):
    """kivi_packed.quantize_and_pack_last_dim's arithmetic without the packing: x (B, nh, D, T), groups of g along T -> int32 codes
    (B, nh, D, T), scale, mn (B, nh, D, T // g)."""
    B_, nh, D, T = x.shape; assert T % g == 0
    y = x.reshape(B_, nh, D, T // g, g); mn = y.amin(-1); mx = y.amax(-1); mi = 2 ** b - 1; sc = (mx - mn) / mi
    q = (y - mn.unsqueeze(-1)).div_(sc.unsqueeze(-1) + 1e-7).clamp_(0, mi).round_().to(torch.int32)
    return q.view(B_, nh, D, T), sc, mn


def pack_words(q, b, nw):
    """pack int32 codes along the last dim, PF = 32 // b per word, little end first; last dim zero-padded to nw * PF."""
    pf = 32 // b; T = q.shape[-1]
    if T < nw * pf: q = torch.cat([q, q.new_zeros(q.shape[:-1] + (nw * pf - T,))], -1)
    sh = torch.arange(0, pf * b, b, device=q.device, dtype=torch.int32)
    return (q.view(q.shape[:-1] + (nw, pf)) << sh).sum(-1, dtype=torch.int32)


def pv_out_fixed(p, vq, vs, vm, bits, group_size, chunk=1024):
    """(a) for the HF packed path: quant.kivi_utils.packed_attn.pv_out with the split count chosen from T only (fixed chunk of
    `chunk` tokens; no dependence on B or on the SM count) and the partial sums reduced in sequential order."""
    from quant.kivi_utils import packed_attn as PA
    B, nh, T = p.shape; nkv, Dp = vq.shape[1], vq.shape[-1]
    p2 = p.contiguous().reshape(B * nh, T); nsplit = max(1, -(-T // chunk))
    part = PA.ext().pv_packed(p2, vq.reshape(B * nkv, T, Dp).contiguous(), vs.reshape(B * nkv, T, vs.shape[-1]).contiguous(),
                              vm.reshape(B * nkv, T, vm.shape[-1]).contiguous(), int(bits), int(group_size), int(nsplit))
    out = part[0].clone()
    for i in range(1, part.shape[0]): out += part[i]
    return out.view(B, nh, -1)


# ------------------------------------------------------------------------------------------------------------- engine
def _pad(x, M):
    return x if x.shape[0] == M else torch.cat([x, x.new_zeros((M - x.shape[0],) + tuple(x.shape[1:]))], 0)


class Engine:
    def __init__(s, model, mode='fake'):
        import model.KIVICache as KC, model.tf5.convert as CV
        from model.kv_rotation import hadamard
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        assert mode in ('fp', 'fake', 'packed')
        s.m, s.mode, s.fp, s.KC, s.CV, s.rope = model, mode, mode == 'fp', KC, CV, apply_rotary_pos_emb
        s.kc = model.config.kivi_config; s.layers = model.model.layers; s.nl = len(s.layers)
        assert s.kc.residual_length == R and s.kc.sink == SINK and not s.kc.packing and s.kc.k_quant_scheme == 'channel'
        model.config.quant_kv_output = False
        # (d) fp mode no longer changes the shared kivi_config at construction (engine93 set residual_length = 1e9 there, which
        # broke a later engine85 in the same process); the override is applied only inside prefill and restored.
        assert s.KC.fake_quant.__name__ == '_rotated_fake_quant'
        if mode == 'packed':
            assert not getattr(s.kc, 'enable_think', False) or not any(int(x or 0) for x in list(s.kc.k_pruning_dim) + list(s.kc.v_pruning_dim)), 'packed: no ThinK pruning'
            assert all(int(b) in (2, 3, 4, 8) for b in list(s.kc.k_bits) + list(s.kc.v_bits)), 'packed: bits 2 / 3 / 4 / 8'
            s.H = hadamard(128, 'cuda', torch.bfloat16); s.Hf = s.H.float()
        s.on_step = None

    # ---- buffers
    def alloc(s, B, Tmax):
        s.B, s.Tmax = B, (Tmax + CH - 1) // CH * CH; dev = getattr(s, 'dev', 'cuda')
        if s.mode != 'packed':
            z = lambda: torch.zeros(B, 8, s.Tmax, 128, device=dev, dtype=torch.bfloat16)   # zeros: no NaN tail (E-0093 step B T3)
            s.K = [z() for _ in range(s.nl)]; s.V = [z() for _ in range(s.nl)]
        else:
            kc = s.kc; P = dict(TMAX=s.Tmax, kb=[int(x) for x in kc.k_bits], vb=[int(x) for x in kc.v_bits], kg=[int(x) for x in kc.k_group_size],
                                vg=[int(x) for x in kc.v_group_size])
            P['fk'] = [-(-SINK // g) * g for g in P['kg']]; assert max(P['fk']) <= R
            bf = dict(device=dev, dtype=torch.bfloat16); i32 = dict(device=dev, dtype=torch.int32)
            P['Kq'] = [torch.zeros(B, 8, 128, s.Tmax // 128 * wpw(P['kb'][l]), **i32) for l in range(s.nl)]
            P['Ks'] = [torch.zeros(B, 8, 128, s.Tmax // P['kg'][l], **bf) for l in range(s.nl)]; P['Km'] = [x.clone() for x in P['Ks']]
            P['Vq'] = [torch.zeros(B, 8, s.Tmax, wpw(P['vb'][l]), **i32) for l in range(s.nl)]
            P['Vs'] = [torch.zeros(B, 8, s.Tmax, 128 // P['vg'][l], **bf) for l in range(s.nl)]; P['Vm'] = [x.clone() for x in P['Vs']]
            P['Ksk'] = [torch.zeros(B, 8, R, 128, **bf) for _ in range(s.nl)]; P['Krg'] = [torch.zeros(B, 8, R, 128, **bf) for _ in range(s.nl)]
            P['Vsk'] = [torch.zeros(B, 8, 16, 128, **bf) for _ in range(s.nl)]; P['Vrg'] = [torch.zeros(B, 8, 2 * R, 128, **bf) for _ in range(s.nl)]
            s.P = P
        s.km = torch.ones(s.nl, B, 8, 128, device=dev, dtype=torch.bfloat16); s.vm = s.km.clone()

    def free(s):
        s.K = s.V = s.P = s.km = s.vm = None; torch.cuda.empty_cache()

    # ---- packed helpers
    def _qk_group(s, l, r, a, x):
        """quantize K positions [a + f0, a + 128) of row r from x (1, 8, L, 128) raw bf16 (L = 128 - f0)."""
        P = s.P; g, b = P['kg'][l], P['kb'][l]; f0 = 128 - x.shape[2]; nw = wpw(b)
        q, sc, mn = quant_codes((x @ s.H).transpose(2, 3).contiguous(), g, b)
        if f0: q = torch.cat([q.new_zeros(q.shape[:-1] + (f0,)), q], -1)
        P['Kq'][l][r, :, :, a // 128 * nw:(a // 128 + 1) * nw] = pack_words(q, b, nw)[0]
        P['Ks'][l][r, :, :, (a + f0) // g:(a + 128) // g] = sc[0]; P['Km'][l][r, :, :, (a + f0) // g:(a + 128) // g] = mn[0]

    @staticmethod
    def _pack(x, g, b):
        q, sc, mn = quant_codes(x, g, b)
        return pack_words(q, b, wpw(b)), sc, mn

    @torch.no_grad()
    def prefill(s, ids, r):
        n = len(ids)
        keep = (s.kc.residual_length, getattr(s.kc, 'enable_think', None))
        if s.mode != 'fake':
            s.kc.residual_length = 10 ** 9
            if s.fp: s.kc.enable_think = False
        try:
            c = s.CV.make_kivi_cache(s.m.config)
            lg = s.m(torch.tensor([ids], device='cuda'), cache=c, use_cache=True, logits_to_keep=1).logits[:, -1]
        finally:
            s.kc.residual_length = keep[0]
            if keep[1] is not None: s.kc.enable_think = keep[1]
        cat = lambda a, b: a if b is None else (b if a is None else torch.cat([a, b], 2))
        for l in range(s.nl):
            k = cat(c.key_states_quant_trans_cache[l], c.key_states_full_cache[l]); v = cat(c.value_states_quant_cache[l], c.value_states_full_cache[l])
            assert k.shape[2] == v.shape[2] == n
            if s.mode != 'packed':
                s.K[l][r, :, :n] = k[0]; s.V[l][r, :, :n] = v[0]
                for M, x in ((s.km, c.key_keep_mask_cache[l]), (s.vm, c.value_keep_mask_cache[l])):
                    M[l, r] = 1 if x is None else x[0].to(M.dtype)
                continue
            assert c.key_states_quant_trans_cache[l] is None and c.value_states_quant_cache[l] is None   # raw K / V
            s._store_raw(l, r, k[0], v[0], n)
        return lg[0].float()

    def _store_raw(s, l, r, k, v, n):
        """packed mode: store raw prefill K / V (8, n, 128) of layer l in row r (sink, packed groups, rings)."""
        if True:
            P = s.P; f = P['fk'][l]
            P['Ksk'][l][r, :, :min(f, n)] = k[:, :min(f, n)]; kq_end = (n // R) * R
            for a in range(0, kq_end, R):
                f0 = f if a == 0 else 0; s._qk_group(l, r, a, k[None, :, a + f0:a + R])
            for t in range(kq_end, n): P['Krg'][l][r, :, t % R] = k[:, t]
            P['Vsk'][l][r, :, :min(SINK, n)] = v[:, :min(SINK, n)]
            if n - R > SINK:
                vb, vg = P['vb'][l], P['vg'][l]
                code, sc, mn = s._pack(v[None, :, SINK:n - R] @ s.H, vg, vb)
                P['Vq'][l][r, :, SINK:n - R] = code[0]; P['Vs'][l][r, :, SINK:n - R] = sc[0]; P['Vm'][l][r, :, SINK:n - R] = mn[0]
            for t in range(max(0, n - 2 * R), n): P['Vrg'][l][r, :, t % (2 * R)] = v[:, t]

    def move(s, src, dst, n):
        if s.mode != 'packed':
            for l in range(s.nl):
                s.K[l][dst, :, :n] = s.K[l][src, :, :n]; s.V[l][dst, :, :n] = s.V[l][src, :, :n]
        else:
            for key in ('Kq', 'Ks', 'Km', 'Vq', 'Vs', 'Vm', 'Ksk', 'Krg', 'Vsk', 'Vrg'):
                for x in s.P[key]: x[dst] = x[src]
        s.km[:, dst] = s.km[:, src]; s.vm[:, dst] = s.vm[:, src]

    # ---- one decode step
    @torch.no_grad()
    def step(s, toks, lens):
        A = len(toks); outs = []
        for a0 in range(0, A, MF):
            outs.append(s._step(toks[a0:a0 + MF], lens[a0:a0 + MF], a0))
        return outs[0] if len(outs) == 1 else torch.cat(outs, 0)

    def _step(s, toks, lens, r0):
        """rows r0 .. r0+A-1 (A <= MF); every dense op on MF rows."""
        A = len(toks); dev = 'cuda'; rows = torch.arange(r0, r0 + A, device=dev); ln = torch.tensor(lens, device=dev)
        ln32 = ln.to(torch.int32); lnp = _pad(ln, MF); nch = (max(lens) + 1 + CH - 1) // CH
        x = s.m.model.embed_tokens(_pad(torch.tensor(toks, device=dev), MF)[:, None]); cos, sin = s.m.model.rotary_emb(x, lnp[:, None])
        new = [n + 1 for n in lens]; kr = [i for i, n in enumerate(new) if n % R == 0]
        if s.mode == 'packed':
            vr = [i for i, n in enumerate(new) if n - R - 1 >= SINK]
        else:
            vr = [i for i, n in enumerate(new) if n > R]
        vi = torch.tensor([r0 + i for i in vr], device=dev); vp = torch.tensor([new[i] - R - 1 for i in vr], device=dev)
        vsink = (vp < SINK)[:, None, None, None] if vr and s.mode == 'fake' and min(new[i] - R - 1 for i in vr) < SINK else None
        ks_rows = [i for i, n in enumerate(lens) if s.mode == 'packed' and n < max(s.P['fk'])]
        vs_rows = [i for i, n in enumerate(lens) if n < SINK]
        for l, lay in enumerate(s.layers):
            at = lay.self_attn; h = lay.input_layernorm(x)
            q = at.q_norm(at.q_proj(h).view(MF, 1, 32, 128)).transpose(1, 2); k = at.k_norm(at.k_proj(h).view(MF, 1, 8, 128)).transpose(1, 2)
            v = at.v_proj(h).view(MF, 1, 8, 128); q, k = s.rope(q, k, cos, sin)
            if s.mode != 'packed':
                K, V = s.K[l], s.V[l]; K[rows, :, ln] = k[:A, :, 0]; V[rows, :, ln] = v[:A, 0]
                o = attn_decode(q[:A, :, 0], ln32, K[r0:], V[r0:], nch)
            else:
                P = s.P; f = P['fk'][l]
                P['Krg'][l][rows, :, ln % R] = k[:A, :, 0]; P['Vrg'][l][rows, :, ln % (2 * R)] = v[:A, 0]
                for i in ks_rows:
                    if lens[i] < f: P['Ksk'][l][r0 + i, :, lens[i]] = k[i, :, 0]
                for i in vs_rows: P['Vsk'][l][r0 + i, :, lens[i]] = v[i, 0]
                qf = q[:, :, 0].float(); qr = (qf.reshape(MF * 32, 128) @ s.Hf).view(MF, 32, 128)
                sl = {key: [x[r0:] for x in P[key]] for key in ('Kq', 'Ks', 'Km', 'Vq', 'Vs', 'Vm', 'Ksk', 'Krg', 'Vsk', 'Vrg')}
                o1, o2 = attn_decode_packed(q[:A, :, 0], qr[:A], ln32, dict(P, **sl), l, nch)
                o = _pad(o1, MF) + (_pad(o2, MF).reshape(MF * 32, 128) @ s.Hf.T).view(MF, 32, 128)
            o = _pad(o, MF).to(torch.bfloat16)
            x = x + at.o_proj(o.reshape(MF, 1, 4096)); x = x + lay.mlp(lay.post_attention_layernorm(x))
            if s.fp: continue
            if s.mode == 'fake':
                for i in kr:
                    r = r0 + i; a, b = new[i] - R, new[i]; g = s.kc.k_group_size[l]; xk = K[r:r + 1, :, a:b] * s.km[l, r][None, :, None]
                    f = -(-SINK // g) * g if a == 0 else 0
                    if f < R: xk = torch.cat([xk[:, :, :f], s.KC.fake_quant(xk[:, :, f:].contiguous(), g, s.kc.k_bits[l], 'channel')], 2)
                    K[r:r + 1, :, a:b] = xk
                if vr:
                    vm = _pad(s.vm[l][vi][:, :, None], MF); xv = _pad(V[vi, :, vp][:, :, None], MF) * vm
                    y = s.KC.fake_quant(xv.contiguous(), s.kc.v_group_size[l], s.kc.v_bits[l], 'token')
                    if vsink is not None: y = torch.where(_pad(vsink, MF), xv, y)
                    V[vi, :, vp] = (y * vm)[:len(vr), :, 0]
            else:
                for i in kr:
                    r = r0 + i; a = new[i] - R; f0 = P['fk'][l] if a == 0 else 0
                    s._qk_group(l, r, a, P['Krg'][l][r:r + 1, :, f0:R])
                if vr:
                    xv = _pad(P['Vrg'][l][vi, :, vp % (2 * R)][:, :, None], MF) @ s.H
                    code, sc, mn = s._pack(xv.contiguous(), P['vg'][l], P['vb'][l]); nv = len(vr)
                    P['Vq'][l][vi, :, vp] = code[:nv, :, 0]; P['Vs'][l][vi, :, vp] = sc[:nv, :, 0]; P['Vm'][l][vi, :, vp] = mn[:nv, :, 0]
        return s.m.lm_head(s.m.model.norm(x))[:, 0].float()[:A]

    @torch.no_grad()
    def choose(s, lg, us, greedy):
        A = lg.shape[0]; outs = []
        for a0 in range(0, A, MF):
            outs += s._choose(_pad(lg[a0:a0 + MF], MF), list(us[a0:a0 + MF]) + [0.5] * (MF - len(us[a0:a0 + MF])), greedy)[:min(MF, A - a0)]
        return outs

    def _choose(s, lg, us, greedy):
        return E85.Engine.choose(s, lg, us, greedy)

    def run(s, items, cap, greedy, seed, on_done, stops=(IM_END, EOT), log=print):
        """engine85.run with per-item caps (item['cap'] overrides cap) and an optional s.on_step(active_states, logits) hook."""
        B = min(s.B, len(items)); q = list(items); act = []
        t0 = time.time(); nstep = 0; ntok = 0
        def feed(st, lg_row):
            t, m, lp, e = lg_row
            fz = st['it'].get('force')
            if fz is not None and len(st['gen']) < len(fz): t = fz[len(st['gen'])]
            st['gen'].append(int(t)); st['mg'].append(round(m, 2)); st['lp'].append(round(lp, 3)); st['ent'].append(round(e, 3))
            return int(t) in stops or len(st['gen']) == st['cap']
        def finish(st):
            g = st['gen']; on_done(st['it'], dict(gen_ids=g, stop=g[-1] if g[-1] in stops else None, hit_cap=g[-1] not in stops, n_tokens=len(g), prompt_len=st['n0'],
                    gold_first_lp=st['gl'], first_margin=st['mg'][0], margins=st['mg'], lps=st['lp'], ents=st['ent'], sec_prefill=st['tp'], sec_decode=time.time() - st['t'], step_end=nstep))
        while q or act:
            while q and len(act) < B:
                it = q.pop(0); t = time.time(); lg = s.prefill(it['ids'], len(act)); u = np.random.default_rng([seed, it['idx']]).random(it.get('cap', cap))
                st = dict(it=it, gen=[], mg=[], lp=[], ent=[], n0=len(it['ids']), u=u, t=time.time(), tp=time.time() - t, cap=it.get('cap', cap))
                st['gl'] = float(torch.log_softmax(lg, -1)[it['gold_first']]) if it.get('gold_first') is not None else None
                if s.on_step is not None: s.on_step([st], lg[None], prefill=True)
                if feed(st, s.choose(lg[None], [u[0]], greedy)[0]): finish(st)
                else: act.append(st)
            if not act: continue
            lens = [st['n0'] + len(st['gen']) - 1 for st in act]
            lg = s.step([st['gen'][-1] for st in act], lens); nstep += 1; ntok += len(act)
            if s.on_step is not None: s.on_step(act, lg, prefill=False)
            out = s.choose(lg, [st['u'][len(st['gen'])] for st in act], greedy)
            dead = [i for i, (st, o) in enumerate(zip(act, out)) if feed(st, o)]
            for i in sorted(dead, reverse=True):
                finish(act[i]); j = len(act) - 1
                if i != j:
                    s.move(j, i, act[j]['n0'] + len(act[j]['gen'])); act[i] = act[j]
                act.pop()
            if nstep % 500 == 0: log(f'[e93x] step {nstep} active {len(act)} queue {len(q)} maxlen {max(lens)} tok {ntok} {ntok / (time.time() - t0):.0f} tok/s')
        log(f'[e93x] endpoint: {nstep} steps {ntok} tokens {time.time() - t0:.0f}s')


def set_kv_bits(model, kbits, vbits):
    """mixed per-layer K / V bit widths (lists of 36 ints in {2,3,4,8}) on the model's kivi_config (group 128 kept)."""
    kc = model.config.kivi_config; n = len(kc.k_bits); assert len(kbits) == len(vbits) == n
    kc.k_bits = [int(x) for x in kbits]; kc.v_bits = [int(x) for x in vbits]
    return kc
