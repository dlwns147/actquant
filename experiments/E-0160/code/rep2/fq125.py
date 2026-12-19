"""E-0125 p1: mixed-width GDN state fake quant IN PLACE on vLLM's own fp32 ssm_state (replaces vllm111 codec store + s32_118 shadow path).

vLLM keeps its fp32 state for every head and runs its own single GDN kernel (prefill: chunked kernel; decode:
fused_sigmoid_gating_delta_rule_update), exactly as arms A0 / PK. After each state write, ONE Triton launch per GDN layer
(program = (row, compressed head)) rewrites the compressed heads of the plan in place; fp32 heads (plan width 32) are never touched.

Plan = the GGA plan file (S20 / S30 / joint plans: d['plan'][layer] = (bits [H], w [H, K]), widths {2, 4, 6, 8, 16, 32}; layers sorted).
Per head width b:
  32    : untouched (vLLM fp32).
  16    : x <- fp16(x) after every write (= the codec's fp16 pivot head, which stores fp16 of the full update every step).
  2..8  : GGA (statecodecs.fit_codes, rtn, group 32 for 2-bit heads; gdn98k._enc_tile arithmetic: IEEE div / sqrt, rint, fp16 factors)
          + PureWrite-S8 (FP8 E4M3 queue of 8 (p, v) pairs with fp32 per-vector scales), as gdn98k _p1 / _p2:
          vLLM's state for such a head always holds the LOGICAL state S = O + sum_j p_j v_j^T (queue order), O = the GGA-rounded part.
          prompt end (MODE 0): O = GGA(S_prompt_end), queue empty (scales 0)            -> S = O.
          decode    (MODE 1): vLLM already wrote S_full = A S_old + beta k v^T (A x = a (x - beta k (k^T x)), a = exp(g)). With the queue
            (P_j, V_j) of S_old: A O = S_full - sum_j (A P_j) V_j^T - beta k v^T; R_j = fp8(A P_j); O' = GGA(A O + R_0 V_0^T);
            queue <- (R_1..R_7, fp8(beta k)), (V_1..V_7, fp8(v)); S <- O' + sum_{j=1..7} R_j V_j^T + fp8(beta k) fp8(v)^T;
            output o <- bf16(o_vllm + sum_j ((R_j - A P_j)^T q) V_j) (the codec's PW output term; q l2-normed and scaled by K^-0.5).
Differences from the old codec path (numerics, by design): (1) A O is recovered by subtraction from vLLM's S_full (fp32 rounding of
  vLLM's kernel order, ~1e-7 relative) instead of being decoded from codes; (2) row / column sums of the GGA fit run over the whole 128 x 128
  tile in Triton's reduction order (the codec: 32-column blocks); (3) g / beta for A: fp32 torch (-exp(A_log) softplus(a + dt_bias),
  sigmoid(b)) as vLLM's kernel, the old codec used bf16 sigmoid(b); (4) fp32 heads run in vLLM's full-head kernel call instead of a sliced
  second call. No codes are packed: stored values = the codec's decoded values (r c z), so the byte ledger (bytes formula) is unchanged.
No host sync on the step path: per-layer head lists / widths are built once at install; launch grid = (rows x compressed heads) from
  shapes only; padding / null slots (index <= 0, vLLM's NULL_BLOCK_ID / PAD) are skipped inside the kernel.
usage: fq125.install(plan_path) BEFORE vllm.LLM(...) (VLLM_ENABLE_V1_MULTIPROCESSING=0). Stats: STATS (launch counts, host-side only)."""
import os
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

M_PW = 8
STATS = dict(dec_launch=0, pre_launch=0, layers_c=0, heads_c=0, heads_16=0, heads_32=0)
S = dict(plan=None, lay={}, q={}, cur=None, nw=int(os.environ.get('E125_NW', '8')), fast=os.environ.get('E125_FAST', '1') == '1',
         fused=os.environ.get('E125_FUSED', '1') == '1', nopw=int(os.environ.get('E125_NOPW', '0')), ls=int(os.environ.get('E132_LS', '0')), cnt={})
# E-0132 late switch (K3-LS20): state after t processed tokens is fp32 (vLLM native) while t < LS and S-plan fake-quant (GGA + PW) once t >= LS.
# per (layer, state slot) token counter; crossing rows: native decode step, then MODE 0 encode (queue empty); later rows: fused decode.


@triton.jit
def _half(x):
    return tl.minimum(tl.maximum(x, 5.960464477539063e-08), 65504.0).to(tl.float16).to(tl.float32)


@triton.jit
def _codes(y, two, qmax):
    z2 = tl.where(y >= 0, 1.0, -1.0) * tl.where(tl.abs(y) >= 2, 3.0, 1.0)
    zr = tl.minimum(tl.maximum(libdevice.rint(y), -qmax), qmax)
    return tl.where(two, z2, zr)


@triton.jit
def _fp8(x, AX: tl.constexpr):
    """gdn98k._fp8: per vector along AX -> (fp8 codes, scale) with codes.f32 * scale == statequant fp8_vec(x) (scale 0 for 0)."""
    amax = tl.max(tl.abs(x), AX)
    s = tl.div_rn(amax, 448.0)
    safe = tl.where(s > 0, s, 1.0)
    if AX == 1:
        y = tl.div_rn(x, safe[:, None])
    else:
        y = tl.div_rn(x, safe)
    c = tl.minimum(tl.maximum(y, -448.0), 448.0).to(tl.float8e4nv)
    return c, tl.where(s > 0, safe, 0.0)


@triton.jit
def _gga(x, w, b, K: tl.constexpr, V: tl.constexpr, FAST: tl.constexpr):
    """statecodecs.fit_codes (rtn) of one [K, V] tile -> decoded values (rr * c) * z (= gdn98k _enc_tile + _dec_tile).
    FAST: per-element divisions by a row / column factor become multiplications by its IEEE reciprocal (last-ulp differences
    in y can flip a code at an exact rounding boundary); the column max uses div_rn(max |y0|, qmax) == max(div_rn(|y0|, qmax))."""
    two = b == 2
    qmax = tl.where(two, 3.0, ((1 << (b - 1)) - 1).to(tl.float32))
    ax = tl.abs(x)
    if b == 2:
        mg = tl.sum(tl.reshape(ax, [K, V // 32, 32]), 2) * (1.0 / 32)
        rg = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(mg, 1e-20), w[:, None])))
        rr = tl.reshape(tl.broadcast_to(rg[:, :, None], [K, V // 32, 32]), [K, V])
    else:
        mf = tl.sum(ax, 1) * (1.0 / V)
        rf = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(mf, 1e-20), w)))
        rr = tl.broadcast_to(rf[:, None], [K, V])
    if FAST:
        y0 = x * tl.div_rn(1.0, rr)
        c0 = _half(tl.div_rn(tl.max(tl.abs(y0), 0), qmax))
        z = _codes(y0 * tl.div_rn(1.0, c0)[None, :], two, qmax)
    else:
        y0 = tl.div_rn(x, rr)
        c0 = _half(tl.max(tl.div_rn(tl.abs(y0), qmax), 0))
        z = _codes(tl.div_rn(y0, c0[None, :]), two, qmax)
    vq = rr * z
    ww = (w * w)[:, None]
    num = tl.sum((ww * vq) * x, 0); den = tl.sum(ww * (vq * vq), 0)
    c = _half(tl.where(den > 0, tl.div_rn(num, tl.maximum(den, 1e-30)), c0))
    if FAST:
        z = _codes(y0 * tl.div_rn(1.0, c)[None, :], two, qmax)
    else:
        z = _codes(tl.div_rn(y0, c[None, :]), two, qmax)
    return (rr * c[None, :]) * z


@triton.jit
def _row(T, jj, j: tl.constexpr):
    return tl.sum(tl.where(jj[:, None] == j, T, 0.0), 0)


@triton.jit
def _fq(SSM, s_n, s_h, IDX, HL, BL, WT, Qp, Kp, Vp, sq_n, sq_h, sk_n, sk_h, sv_n, sv_h, Gp, Bp, Op, so_n, so_h,
        QP, QPS, QV, QVS, scale,
        HC: tl.constexpr, H: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr, MODE: tl.constexpr, FAST: tl.constexpr, NOPW: tl.constexpr = 0):
    pid = tl.program_id(0); n = pid // HC; i = pid % HC
    slot = tl.load(IDX + n).to(tl.int64)
    if slot > 0:
        h = tl.load(HL + i); b = tl.load(BL + i)
        kk = tl.arange(0, K); vv = tl.arange(0, V)
        base = slot * s_n + h * s_h
        off = kk[:, None] + vv[None, :] * K                                   # vLLM layout [V, K] -> tile [K, V]
        x = tl.load(SSM + base + off)
        if b == 16:
            tl.store(SSM + base + off, x.to(tl.float16).to(tl.float32))
        else:
            w = tl.load(WT + h * K + kk)
            jj = tl.arange(0, M)
            qr = (slot * M + jj) * H + h                                       # queue [NS, M, H, *]
            if MODE == 0:
                xs = _gga(x, w, b, K, V, FAST)
                tl.store(SSM + base + off, xs)
                tl.store(QPS + qr, tl.zeros([M], tl.float32)); tl.store(QVS + qr, tl.zeros([M], tl.float32))
                tl.store(QP + qr[:, None] * K + kk[None, :], tl.zeros([M, K], tl.uint8))
                tl.store(QV + qr[:, None] * V + vv[None, :], tl.zeros([M, V], tl.uint8))
            elif NOPW:   # p60 U8N: GGA round of vLLM's S_full, no PW queue (E125_NOPW=1, needs E125_FUSED=0)
                tl.store(SSM + base + off, _gga(x, w, b, K, V, FAST))
            else:
                hk = h // REP
                q = tl.load(Qp + n * sq_n + hk * sq_h + kk).to(tl.float32); k = tl.load(Kp + n * sk_n + hk * sk_h + kk).to(tl.float32)
                q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
                q = q * scale
                a = tl.exp(tl.load(Gp + n * H + h)); beta = tl.load(Bp + n * H + h)
                bk = beta * k
                vnew = tl.load(Vp + n * sv_n + h * sv_h + vv).to(tl.float32)
                Pc = tl.load(QP + qr[:, None] * K + kk[None, :])
                Vc = tl.load(QV + qr[:, None] * V + vv[None, :])
                Ps = tl.load(QPS + qr); Vs = tl.load(QVS + qr)
                P = Pc.to(tl.float8e4nv, bitcast=True).to(tl.float32) * Ps[:, None]
                Vb = Vc.to(tl.float8e4nv, bitcast=True).to(tl.float32) * Vs[:, None]
                Ap = a * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None])
                Rc, Rs = _fp8(Ap, 1)
                Rv = Rc.to(tl.float32) * Rs[:, None]
                cj = tl.sum((Rv - Ap) * q[None, :], 1)
                dl = tl.sum(cj[:, None] * Vb, 0)
                ao = x
                for j in tl.static_range(M):
                    ao = ao - _row(Ap, jj, j)[:, None] * _row(Vb, jj, j)[None, :]
                ao = ao - bk[:, None] * vnew[None, :]
                om = ao + _row(Rv, jj, 0)[:, None] * _row(Vb, jj, 0)[None, :]
                xs = _gga(om, w, b, K, V, FAST)
                for j in tl.static_range(1, M):
                    xs = xs + _row(Rv, jj, j)[:, None] * _row(Vb, jj, j)[None, :]
                pc, ps = _fp8(bk, 0)
                vc, vs = _fp8(vnew, 0)
                xs = xs + (pc.to(tl.float32) * ps)[:, None] * (vc.to(tl.float32) * vs)[None, :]
                tl.store(SSM + base + off, xs)
                op = Op + n * so_n + h * so_h + vv
                o = tl.load(op).to(tl.float32)
                tl.store(op, (o + dl).to(tl.bfloat16))
                tl.debug_barrier()                                              # all queue loads done before the shift
                sm = jj >= 1
                qs = (slot * M + jj - 1) * H + h
                tl.store(QP + qs[:, None] * K + kk[None, :], Rc.to(tl.uint8, bitcast=True), mask=sm[:, None] & (kk[None, :] < K))
                tl.store(QPS + qs, Rs, mask=sm)
                tl.store(QV + qs[:, None] * V + vv[None, :], Vc, mask=sm[:, None] & (vv[None, :] < V))
                tl.store(QVS + qs, Vs, mask=sm)
                ql = (slot * M + M - 1) * H + h
                tl.store(QP + ql * K + kk, pc.to(tl.uint8, bitcast=True)); tl.store(QPS + ql, ps)
                tl.store(QV + ql * V + vv, vc.to(tl.uint8, bitcast=True)); tl.store(QVS + ql, vs)


@triton.jit
def _fdec(SSM, s_n, s_h, IDX, BW, WT, Qp, Kp, Vp, sq_n, sq_h, sk_n, sk_h, sv_n, sv_h, Gp, Bp, Op, QP, QPS, QV, QVS, scale,
          H: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr, FAST: tl.constexpr, DBG: tl.constexpr = 0):
    """fused decode (E125_FUSED=1): ONE kernel per GDN layer for all rows x heads replaces vLLM's fused_sigmoid_gating_delta_rule_update:
    GDN step (S <- S e^g; delta = (v - S^T k) beta; S <- S + k delta^T; o = S^T q, q / k l2-normed (eps 1e-6), q scaled; index <= 0 ->
    zero initial state, no store, as vLLM's NULL_BLOCK_ID), then per head width: 32 store S, 16 store fp16(S), else the PW + GGA step of _fq
    MODE 1. One read and one write of the state per step (vs two of each for vLLM's kernel + the separate pass)."""
    pid = tl.program_id(0); n = pid // H; h = pid % H
    slot = tl.load(IDX + n).to(tl.int64); ok = slot > 0
    kk = tl.arange(0, K); vv = tl.arange(0, V)
    base = tl.where(ok, slot, 0) * s_n + h * s_h
    off = kk[:, None] + vv[None, :] * K
    hk = h // REP
    q = tl.load(Qp + n * sq_n + hk * sq_h + kk).to(tl.float32); k = tl.load(Kp + n * sk_n + hk * sk_h + kk).to(tl.float32)
    q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * scale
    a = tl.exp(tl.load(Gp + n * H + h)); beta = tl.load(Bp + n * H + h)
    vnew = tl.load(Vp + n * sv_n + h * sv_h + vv).to(tl.float32)
    x = tl.load(SSM + base + off, mask=ok & (off >= 0), other=0.0)
    st = x * a
    kv = tl.sum(st * k[:, None], 0)
    delta = (vnew - kv) * beta
    st = st + k[:, None] * delta[None, :]
    o = tl.sum(st * q[:, None], 0)
    op = Op + (n * H + h) * V + vv
    b = tl.load(BW + h)
    if (b == 32) | (slot <= 0):
        tl.store(SSM + base + off, st, mask=ok & (off >= 0))
        tl.store(op, o.to(tl.bfloat16))
    elif b == 16:
        tl.store(SSM + base + off, st.to(tl.float16).to(tl.float32))
        tl.store(op, o.to(tl.bfloat16))
    else:
        w = tl.load(WT + h * K + kk)
        jj = tl.arange(0, M)
        qr = (slot * M + jj) * H + h
        bk = beta * k
        Pc = tl.load(QP + qr[:, None] * K + kk[None, :])
        Vc = tl.load(QV + qr[:, None] * V + vv[None, :])
        Ps = tl.load(QPS + qr); Vs = tl.load(QVS + qr)
        P = Pc.to(tl.float8e4nv, bitcast=True).to(tl.float32) * Ps[:, None]
        Vb = Vc.to(tl.float8e4nv, bitcast=True).to(tl.float32) * Vs[:, None]
        Ap = a * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None])
        Rc, Rs = _fp8(Ap, 1)
        Rv = Rc.to(tl.float32) * Rs[:, None]
        cj = tl.sum((Rv - Ap) * q[None, :], 1)
        dl = tl.sum(cj[:, None] * Vb, 0)
        ao = st
        if (DBG != 2) and (DBG != 3):
            for j in tl.static_range(M):
                ao = ao - _row(Ap, jj, j)[:, None] * _row(Vb, jj, j)[None, :]
            ao = ao - bk[:, None] * vnew[None, :]
            ao = ao + _row(Rv, jj, 0)[:, None] * _row(Vb, jj, 0)[None, :]
        if (DBG == 1) or (DBG == 3):
            xs = ao
        else:
            xs = _gga(ao, w, b, K, V, FAST)
        if (DBG != 2) and (DBG != 3):
            for j in tl.static_range(1, M):
                xs = xs + _row(Rv, jj, j)[:, None] * _row(Vb, jj, j)[None, :]
        pc, ps = _fp8(bk, 0)
        vc, vs = _fp8(vnew, 0)
        xs = xs + (pc.to(tl.float32) * ps)[:, None] * (vc.to(tl.float32) * vs)[None, :]
        tl.store(SSM + base + off, xs)
        tl.store(op, (o.to(tl.bfloat16).to(tl.float32) + dl).to(tl.bfloat16))
        tl.debug_barrier()
        sm = jj >= 1
        qs = (slot * M + jj - 1) * H + h
        tl.store(QP + qs[:, None] * K + kk[None, :], Rc.to(tl.uint8, bitcast=True), mask=sm[:, None] & (kk[None, :] < K))
        tl.store(QPS + qs, Rs, mask=sm)
        tl.store(QV + qs[:, None] * V + vv[None, :], Vc, mask=sm[:, None] & (vv[None, :] < V))
        tl.store(QVS + qs, Vs, mask=sm)
        ql = (slot * M + M - 1) * H + h
        tl.store(QP + ql * K + kk, pc.to(tl.uint8, bitcast=True)); tl.store(QPS + ql, ps)
        tl.store(QV + ql * V + vv, vc.to(tl.uint8, bitcast=True)); tl.store(QVS + ql, vs)


def fused_decode(ssm, idx, j, A_log, a, b, dt_bias, q, k, v):
    """replaces vLLM's decode kernel call: q / k [N, HK, K], v [N, H, V] -> o [1, N, H, V] (v dtype)."""
    L = _layer(j, ssm.device)
    N = q.shape[0]; NS, H, V, K = ssm.shape; HK = k.shape[1]
    assert q.stride(2) == 1 and k.stride(2) == 1 and v.stride(2) == 1 and v.shape[1] == H and ssm.stride(3) == 1 and ssm.stride(2) == K
    g = (-A_log.float().exp() * torch.nn.functional.softplus(a[:N].float() + dt_bias.float())).contiguous()
    beta = b[:N].float().sigmoid().contiguous()
    o = torch.empty(1, N, H, V, dtype=v.dtype, device=v.device)
    QP, QPS, QV, QVS = _queue(j, ssm)
    _fdec[(N * H,)](ssm, ssm.stride(0), ssm.stride(1), idx, L['BW'], L['WT'], q, k, v, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                    v.stride(0), v.stride(1), g, beta, o, QP, QPS, QV, QVS, K ** -0.5,
                    H=H, REP=H // HK, K=K, V=V, M=M_PW, FAST=S['fast'], DBG=S.get('dbg', 0), num_warps=S['nw'], enable_fp_fusion=False)
    STATS['dec_launch'] += 1
    return o


def _layer(j, dev):
    L = S['lay'].get(j)
    if L is None or L['dev'] != dev:
        bits, w = S['plan'][j]
        hc = [h for h, x in enumerate(bits.tolist()) if x != 32]
        L = dict(dev=dev, HC=len(hc), HL=torch.tensor(hc, dtype=torch.int32, device=dev), BL=torch.tensor([int(bits[h]) for h in hc], dtype=torch.int32, device=dev),
                 WT=w.float().contiguous().to(dev), H=len(bits), BW=torch.tensor([int(x) for x in bits.tolist()], dtype=torch.int32, device=dev), anyq=any(int(bits[h]) != 16 for h in hc))
        S['lay'][j] = L
    return L


def _queue(j, ssm):
    """PW queue of layer j for every vLLM state slot: codes uint8 [NS, M, H, K] / [.., V], scales fp32 [NS, M, H] (zeros)."""
    Q = S['q'].get(j)
    NS, H, V, K = ssm.shape
    if Q is None or Q[0].shape[0] != NS:
        Q = (torch.zeros(NS, M_PW, H, K, dtype=torch.uint8, device=ssm.device), torch.zeros(NS, M_PW, H, dtype=torch.float32, device=ssm.device),
             torch.zeros(NS, M_PW, H, V, dtype=torch.uint8, device=ssm.device), torch.zeros(NS, M_PW, H, dtype=torch.float32, device=ssm.device))
        S['q'][j] = Q
    return Q


def _cnt(j, ssm):
    c = S['cnt'].get(j)
    if c is None or c.shape[0] != ssm.shape[0]:
        c = torch.zeros(ssm.shape[0], dtype=torch.int64, device=ssm.device); S['cnt'][j] = c
    return c


def apply_prefill(ssm, idx, j, lens=None):
    if S['ls'] > 0:
        c = _cnt(j, ssm); ok = idx > 0
        c[torch.where(ok, idx.long(), 0)] = torch.where(ok, lens.long(), c[0])      # slot 0 = scratch
        idx = torch.where(lens.long() >= S['ls'], idx, torch.zeros_like(idx))
    apply_prefill_raw(ssm, idx, j)


def apply_prefill_raw(ssm, idx, j):
    L = _layer(j, ssm.device)
    if L['HC'] == 0 or idx.numel() == 0: return
    NS, H, V, K = ssm.shape; assert ssm.stride(3) == 1 and ssm.stride(2) == K and ssm.dtype == torch.float32
    QP, QPS, QV, QVS = _queue(j, ssm); d = ssm
    _fq[(idx.shape[0] * L['HC'],)](ssm, ssm.stride(0), ssm.stride(1), idx, L['HL'], L['BL'], L['WT'], d, d, d, 0, 0, 0, 0, 0, 0, d, d, d, 0, 0,
                                   QP, QPS, QV, QVS, 1.0, HC=L['HC'], H=H, REP=1, K=K, V=V, M=M_PW, MODE=0, FAST=S['fast'], num_warps=S['nw'], enable_fp_fusion=False)
    STATS['pre_launch'] += 1


def apply_decode(ssm, idx, j, A_log, a, b, dt_bias, q, k, v, o):
    """after vLLM's decode kernel: q / k [N, HK, K], v [N, H, V] (inputs as given to the kernel), o [N, H, V] bf16 (kernel output, modified in place)."""
    L = _layer(j, ssm.device)
    if L['HC'] == 0: return
    N = q.shape[0]; NS, H, V, K = ssm.shape; HK = k.shape[1]
    assert q.stride(2) == 1 and k.stride(2) == 1 and v.stride(2) == 1 and o.stride(2) == 1 and v.shape[1] == H
    g = (-A_log.float().exp() * torch.nn.functional.softplus(a[:N].float() + dt_bias.float())).contiguous()
    beta = b[:N].float().sigmoid().contiguous()
    QP, QPS, QV, QVS = _queue(j, ssm)
    _fq[(N * L['HC'],)](ssm, ssm.stride(0), ssm.stride(1), idx, L['HL'], L['BL'], L['WT'], q, k, v, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                        v.stride(0), v.stride(1), g, beta, o, o.stride(0), o.stride(1), QP, QPS, QV, QVS, K ** -0.5,
                        HC=L['HC'], H=H, REP=H // HK, K=K, V=V, M=M_PW, MODE=1, FAST=S['fast'], NOPW=S['nopw'], num_warps=S['nw'], enable_fp_fusion=False)
    STATS['dec_launch'] += 1


def _layer_j(prefix):
    i = int(prefix.split('layers.')[1].split('.')[0]); assert i % 4 != 3, prefix
    return i - i // 4


def load_plan(plan_path):
    d = torch.load(plan_path, map_location='cpu'); keys = sorted(d['plan'])
    assert d.get('group', 32) == 32
    S['plan'] = {j: (d['plan'][k][0].clone(), d['plan'][k][1].clone()) for j, k in enumerate(keys)}
    for j, (bits, w) in S['plan'].items():
        bl = bits.tolist(); assert all(x in (2, 3, 4, 6, 8, 16, 32) for x in bl), bl
        STATS['heads_32'] += sum(x == 32 for x in bl); STATS['heads_16'] += sum(x == 16 for x in bl); STATS['heads_c'] += sum(x not in (16, 32) for x in bl)
        STATS['layers_c'] += any(x != 32 for x in bl)


def install(plan_path):
    assert not (S['nopw'] and S['fused']), 'E125_NOPW needs E125_FUSED=0'
    """patch vLLM's GDN (decode kernel global + _forward_core for prompt end). Independent of vllm111._patch_gdn (must not be installed too)."""
    load_plan(plan_path)
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
    C = QG.QwenGatedDeltaNetAttention
    assert not getattr(C, '_e98', False), 'vllm111 GDN patch is installed: the old state path and fq125 cannot both run'
    if getattr(C, '_e125', False): return
    ofs = QG.fused_sigmoid_gating_delta_rule_update

    def fsg(A_log, a, b, dt_bias, q, k, v, initial_state=None, inplace_final_state=True, cu_seqlens=None, ssm_state_indices=None,
            num_accepted_tokens=None, use_qk_l2norm_in_kernel=False, beta_scale=1.0, **kw):
        j = S['cur']
        if S['ls'] > 0 and j is not None and num_accepted_tokens is None:
            assert S['fused'] and use_qk_l2norm_in_kernel and float(beta_scale) == 1.0 and q.shape[0] == 1 and inplace_final_state
            N = q.shape[1]; idx = ssm_state_indices[:N]; c = _cnt(j, initial_state); cn = c[idx.long().clamp_min(0)] + 1   # tokens processed after this step
            z = torch.zeros_like(idx)
            nat = cn <= S['ls']; fus = ~nat
            r = ofs(A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, initial_state=initial_state, inplace_final_state=inplace_final_state,
                    cu_seqlens=cu_seqlens, ssm_state_indices=torch.where(nat, idx, z) if ssm_state_indices.dim() == 1 else None,
                    num_accepted_tokens=num_accepted_tokens, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, beta_scale=beta_scale, **kw)
            of = fused_decode(initial_state, torch.where(fus, idx, z), j, A_log, a, b, dt_bias, q[0], k[0], v[0])
            o = torch.where(fus[None, :, None, None], of, r[0])
            xi = torch.where(cn == S['ls'], idx, z)
            apply_prefill_raw(initial_state, xi, j)
            c[idx.long().clamp_min(0)] += 1
            return o, r[1]
        if S['fused'] and j is not None and num_accepted_tokens is None:
            assert use_qk_l2norm_in_kernel and float(beta_scale) == 1.0 and q.shape[0] == 1 and inplace_final_state, (use_qk_l2norm_in_kernel, beta_scale, q.shape)
            N = q.shape[1]
            return fused_decode(initial_state, ssm_state_indices[:N], j, A_log, a, b, dt_bias, q[0], k[0], v[0]), None
        r = ofs(A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, initial_state=initial_state, inplace_final_state=inplace_final_state,
                cu_seqlens=cu_seqlens, ssm_state_indices=ssm_state_indices, num_accepted_tokens=num_accepted_tokens,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, beta_scale=beta_scale, **kw)
        j = S['cur']
        if j is None or num_accepted_tokens is not None: return r
        assert use_qk_l2norm_in_kernel and float(beta_scale) == 1.0 and q.shape[0] == 1 and inplace_final_state, (use_qk_l2norm_in_kernel, beta_scale, q.shape)
        o = r[0]; N = q.shape[1]
        apply_decode(initial_state, ssm_state_indices[:N], j, A_log, a, b, dt_bias, q[0], k[0], v[0], o[0])
        return r
    QG.fused_sigmoid_gating_delta_rule_update = fsg
    ofc = C._forward_core

    def core(self, mixed_qkv, b, a, core_attn_out):
        from vllm.forward_context import get_forward_context
        md = get_forward_context().attn_metadata
        md = md.get(self.prefix) if isinstance(md, dict) else None
        if md is None: return ofc(self, mixed_qkv, b, a, core_attn_out)
        assert not (self.use_replayssm or self.enable_packed_recurrent_decode or self.enable_fused_gdn_spec_decode), 'unsupported GDN path'
        assert md.spec_sequence_masks is None
        j = _layer_j(self.prefix); S['cur'] = j
        try: r = ofc(self, mixed_qkv, b, a, core_attn_out)
        finally: S['cur'] = None
        if md.num_prefills > 0:
            apply_prefill(self.kv_cache[1], md.prefill_state_indices, j, (md.prefill_query_start_loc[1:] - md.prefill_query_start_loc[:-1]) if S['ls'] > 0 else None)
        return r
    C._forward_core = core; C._e125 = True
    print(f'[fq125] in-place state fake quant: plan {plan_path} {STATS} num_warps {S["nw"]} fast {S["fast"]} fused {S["fused"]}', flush=True)


@triton.jit
def _fdecA(SSM, s_n, s_h, IDX, BW, WT, SC, Qp, Kp, Vp, sq_n, sq_h, sk_n, sk_h, sv_n, sv_h, Gp, Bp, Op, QP, QPS, QV, QVS, scale,
          H: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr, FAST: tl.constexpr, DBG: tl.constexpr = 0):
    """fused decode (E125_FUSED=1): ONE kernel per GDN layer for all rows x heads replaces vLLM's fused_sigmoid_gating_delta_rule_update:
    GDN step (S <- S e^g; delta = (v - S^T k) beta; S <- S + k delta^T; o = S^T q, q / k l2-normed (eps 1e-6), q scaled; index <= 0 ->
    zero initial state, no store, as vLLM's NULL_BLOCK_ID), then per head width: 32 store S, 16 store fp16(S), else the PW + GGA step of _fq
    MODE 1. One read and one write of the state per step (vs two of each for vLLM's kernel + the separate pass)."""
    pid = tl.program_id(0); n = pid // H; h = pid % H
    slot = tl.load(IDX + n).to(tl.int64); ok = slot > 0
    kk = tl.arange(0, K); vv = tl.arange(0, V)
    base = tl.where(ok, slot, 0) * s_n + h * s_h
    off = kk[:, None] + vv[None, :] * K
    hk = h // REP
    q = tl.load(Qp + n * sq_n + hk * sq_h + kk).to(tl.float32); k = tl.load(Kp + n * sk_n + hk * sk_h + kk).to(tl.float32)
    q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * scale
    a = tl.exp(tl.load(Gp + n * H + h)); beta = tl.load(Bp + n * H + h)
    vnew = tl.load(Vp + n * sv_n + h * sv_h + vv).to(tl.float32)
    x = tl.load(SSM + base + off, mask=ok & (off >= 0), other=0.0)
    st = x * a
    kv = tl.sum(st * k[:, None], 0)
    delta = (vnew - kv) * beta
    st = st + k[:, None] * delta[None, :]
    o = tl.sum(st * q[:, None], 0)
    op = Op + (n * H + h) * V + vv
    b = tl.load(BW + h)
    if (b == 32) | (slot <= 0):
        tl.store(SSM + base + off, st, mask=ok & (off >= 0))
        tl.store(op, o.to(tl.bfloat16))
    elif b == 16:
        tl.store(SSM + base + off, st.to(tl.float16).to(tl.float32))
        tl.store(op, o.to(tl.bfloat16))
    else:
        w = tl.load(WT + h * K + kk)
        jj = tl.arange(0, M)
        qr = (slot * M + jj) * H + h
        bk = beta * k
        Pc = tl.load(QP + qr[:, None] * K + kk[None, :])
        Vc = tl.load(QV + qr[:, None] * V + vv[None, :])
        Ps = tl.load(QPS + qr); Vs = tl.load(QVS + qr)
        P = Pc.to(tl.float8e4nv, bitcast=True).to(tl.float32) * Ps[:, None]
        Vb = Vc.to(tl.float8e4nv, bitcast=True).to(tl.float32) * Vs[:, None]
        Ap = a * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None])
        Rc, Rs = _fp8(Ap, 1)
        Rv = Rc.to(tl.float32) * Rs[:, None]
        cj = tl.sum((Rv - Ap) * q[None, :], 1)
        dl = tl.sum(cj[:, None] * Vb, 0)
        ao = st
        if (DBG != 2) and (DBG != 3):
            for j in tl.static_range(M):
                ao = ao - _row(Ap, jj, j)[:, None] * _row(Vb, jj, j)[None, :]
            ao = ao - bk[:, None] * vnew[None, :]
            ao = ao + _row(Rv, jj, 0)[:, None] * _row(Vb, jj, 0)[None, :]
        tl.store(SC + (pid * K + kk[:, None]) * V + vv[None, :], ao)
        pc, ps = _fp8(bk, 0)
        vc, vs = _fp8(vnew, 0)
        tl.store(op, (o.to(tl.bfloat16).to(tl.float32) + dl).to(tl.bfloat16))
        tl.debug_barrier()
        sm = jj >= 1
        qs = (slot * M + jj - 1) * H + h
        tl.store(QP + qs[:, None] * K + kk[None, :], Rc.to(tl.uint8, bitcast=True), mask=sm[:, None] & (kk[None, :] < K))
        tl.store(QPS + qs, Rs, mask=sm)
        tl.store(QV + qs[:, None] * V + vv[None, :], Vc, mask=sm[:, None] & (vv[None, :] < V))
        tl.store(QVS + qs, Vs, mask=sm)
        ql = (slot * M + M - 1) * H + h
        tl.store(QP + ql * K + kk, pc.to(tl.uint8, bitcast=True)); tl.store(QPS + ql, ps)
        tl.store(QV + ql * V + vv, vc.to(tl.uint8, bitcast=True)); tl.store(QVS + ql, vs)




@triton.jit
def _fdecB(SSM, s_n, s_h, IDX, BW, QP, QPS, QV, QVS, SY, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr):
    pid = tl.program_id(0); n = pid // H; h = pid % H
    slot = tl.load(IDX + n).to(tl.int64); b = tl.load(BW + h)
    if (slot > 0) & (b < 16):
        kk = tl.arange(0, K); vv = tl.arange(0, V)
        xs = tl.load(SY + (pid * K + kk[:, None]) * V + vv[None, :])
        for j in tl.static_range(M):
            qr = (slot * M + j) * H + h
            p = tl.load(QP + qr * K + kk).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + qr)
            v = tl.load(QV + qr * V + vv).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS + qr)
            xs = xs + p[:, None] * v[None, :]
        tl.store(SSM + slot * s_n + h * s_h + kk[:, None] + vv[None, :] * K, xs)


_SC = {}
def _repo_fit():
    from statequant.kernels._stepquant_triton import fit as f
    return f


def fused_decode_r(ssm, idx, j, A_log, a, b, dt_bias, q, k, v):
    """repaired fused decode: replaces vLLM's decode kernel call; compressed heads rounded by the repository kernel."""
    L = _layer(j, ssm.device)
    N = q.shape[0]; NS, H, V, K = ssm.shape; HK = k.shape[1]
    assert q.stride(2) == 1 and k.stride(2) == 1 and v.stride(2) == 1 and v.shape[1] == H and ssm.stride(3) == 1 and ssm.stride(2) == K
    g = (-A_log.float().exp() * torch.nn.functional.softplus(a[:N].float() + dt_bias.float())).contiguous()
    beta = b[:N].float().sigmoid().contiguous()
    o = torch.empty(1, N, H, V, dtype=v.dtype, device=v.device)
    QP, QPS, QV, QVS = _queue(j, ssm)
    sc = _SC.get(j)
    if sc is None or sc.shape[0] < N:
        sc = torch.empty(max(N, 64), H, K, V, dtype=torch.float32, device=ssm.device); _SC[j] = sc
    _fdecA[(N * H,)](ssm, ssm.stride(0), ssm.stride(1), idx, L['BW'], L['WT'], sc, q, k, v, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                     v.stride(0), v.stride(1), g, beta, o, QP, QPS, QV, QVS, K ** -0.5,
                     H=H, REP=H // HK, K=K, V=V, M=M_PW, FAST=0, DBG=0, num_warps=S['nw'], enable_fp_fusion=False)
    if 'bits_r' not in L: L['bits_r'] = torch.clamp(L['BW'], max=16).to(torch.int32)
    y = _repo_fit()(sc[:N], L['bits_r'], L['WT'], 32, bool((L['BW'] == 2).any()))
    _fdecB[(N * H,)](ssm, ssm.stride(0), ssm.stride(1), idx, L['BW'], QP, QPS, QV, QVS, y, H=H, K=K, V=V, M=M_PW, num_warps=S['nw'], enable_fp_fusion=False)
    STATS['dec_launch'] += 1
    return o


def apply_prefill_raw_r(ssm, idx, j):
    """repaired prompt end: repository kernel on the (transposed) state of the rows, queue emptied."""
    L = _layer(j, ssm.device)
    if L['HC'] == 0 or idx.numel() == 0: return
    assert not (L['BW'] == 32).any(), 'repaired path: plan without fp32 heads'
    rows = idx[idx > 0].long()
    if rows.numel() == 0: return
    if 'bits_r' not in L: L['bits_r'] = torch.clamp(L['BW'], max=16).to(torch.int32)
    x = ssm[rows].transpose(-1, -2).contiguous()
    y = _repo_fit()(x, L['bits_r'], L['WT'], 32, bool((L['BW'] == 2).any()))
    ssm[rows] = y.transpose(-1, -2)
    QP, QPS, QV, QVS = _queue(j, ssm)
    QP[rows] = 0; QPS[rows] = 0; QV[rows] = 0; QVS[rows] = 0
    STATS['pre_launch'] += 1


fused_decode = fused_decode_r
apply_prefill_raw = apply_prefill_raw_r


@triton.jit
def _fdecD(SSM, s_n, s_h, IDX, BW, WT, SC, Qp, Kp, Vp, sq_n, sq_h, sk_n, sk_h, sv_n, sv_h, Gp, Bp, Op, QP, QPS, QV, QVS, scale,
           H: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr):
    pid = tl.program_id(0); n = pid // H; h = pid % H
    slot = tl.load(IDX + n).to(tl.int64)
    kk = tl.arange(0, K); vv = tl.arange(0, V)
    op = Op + (n * H + h) * V + vv
    if slot > 0:
        base = slot * s_n + h * s_h
        off = kk[:, None] + vv[None, :] * K
        hk = h // REP
        q = tl.load(Qp + n * sq_n + hk * sq_h + kk).to(tl.float32); k = tl.load(Kp + n * sk_n + hk * sk_h + kk).to(tl.float32)
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
        q = q * scale
        a = tl.exp(tl.load(Gp + n * H + h)); beta = tl.load(Bp + n * H + h)
        vnew = tl.load(Vp + n * sv_n + h * sv_h + vv).to(tl.float32)
        x = tl.load(SSM + base + off)
        bk = beta * k
        kx = tl.sum(k[:, None] * x, 0)
        ao = a * (x - bk[:, None] * kx[None, :])
        o0 = tl.sum(ao * q[:, None], 0) + tl.sum(bk * q, 0) * vnew
        b = tl.load(BW + h)
        if b >= 16:
            xs = ao + bk[:, None] * vnew[None, :]
            if b == 16:
                xs = xs.to(tl.float16).to(tl.float32)
            tl.store(SSM + base + off, xs)
            tl.store(op, o0.to(tl.bfloat16))
        else:
            jj = tl.arange(0, M)
            qr = (slot * M + jj) * H + h
            Pc = tl.load(QP + qr[:, None] * K + kk[None, :])
            Vc = tl.load(QV + qr[:, None] * V + vv[None, :])
            Ps = tl.load(QPS + qr); Vs = tl.load(QVS + qr)
            P = Pc.to(tl.float8e4nv, bitcast=True).to(tl.float32) * Ps[:, None]
            Vb = Vc.to(tl.float8e4nv, bitcast=True).to(tl.float32) * Vs[:, None]
            Ap = a * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None])
            Rc, Rs = _fp8(Ap, 1)
            Rv = Rc.to(tl.float32) * Rs[:, None]
            cj = tl.sum(Rv * q[None, :], 1)
            tl.store(op, (o0 + tl.sum(cj[:, None] * Vb, 0)).to(tl.bfloat16))
            om = ao + _row(Rv, jj, 0)[:, None] * _row(Vb, jj, 0)[None, :]
            tl.store(SC + (pid * K + kk[:, None]) * V + vv[None, :], om)
            pc, ps = _fp8(bk, 0)
            vc, vs = _fp8(vnew, 0)
            tl.debug_barrier()
            sm = jj >= 1
            qs = (slot * M + jj - 1) * H + h
            tl.store(QP + qs[:, None] * K + kk[None, :], Rc.to(tl.uint8, bitcast=True), mask=sm[:, None] & (kk[None, :] < K))
            tl.store(QPS + qs, Rs, mask=sm)
            tl.store(QV + qs[:, None] * V + vv[None, :], Vc, mask=sm[:, None] & (vv[None, :] < V))
            tl.store(QVS + qs, Vs, mask=sm)
            ql = (slot * M + M - 1) * H + h
            tl.store(QP + ql * K + kk, pc.to(tl.uint8, bitcast=True)); tl.store(QPS + ql, ps)
            tl.store(QV + ql * V + vv, vc.to(tl.uint8, bitcast=True)); tl.store(QVS + ql, vs)
    else:
        tl.store(op, tl.zeros([V], tl.bfloat16))


@triton.jit
def _fdecB2(SSM, s_n, s_h, IDX, BW, SY, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr):
    pid = tl.program_id(0); n = pid // H; h = pid % H
    slot = tl.load(IDX + n).to(tl.int64); b = tl.load(BW + h)
    if (slot > 0) & (b < 16):
        kk = tl.arange(0, K); vv = tl.arange(0, V)
        tl.store(SSM + slot * s_n + h * s_h + kk[:, None] + vv[None, :] * K, tl.load(SY + (pid * K + kk[:, None]) * V + vv[None, :]))


def fused_decode_d(ssm, idx, j, A_log, a, b, dt_bias, q, k, v):
    L = _layer(j, ssm.device)
    N = q.shape[0]; NS, H, V, K = ssm.shape; HK = k.shape[1]
    assert q.stride(2) == 1 and k.stride(2) == 1 and v.stride(2) == 1 and v.shape[1] == H and ssm.stride(3) == 1 and ssm.stride(2) == K
    g = (-A_log.float().exp() * torch.nn.functional.softplus(a[:N].float() + dt_bias.float())).contiguous()
    beta = b[:N].float().sigmoid().contiguous()
    o = torch.empty(1, N, H, V, dtype=v.dtype, device=v.device)
    QP, QPS, QV, QVS = _queue(j, ssm)
    sc = _SC.get(j)
    if sc is None or sc.shape[0] < N:
        sc = torch.empty(max(N, 64), H, K, V, dtype=torch.float32, device=ssm.device); _SC[j] = sc
    _fdecD[(N * H,)](ssm, ssm.stride(0), ssm.stride(1), idx, L['BW'], L['WT'], sc, q, k, v, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                     v.stride(0), v.stride(1), g, beta, o, QP, QPS, QV, QVS, K ** -0.5, H=H, REP=H // HK, K=K, V=V, M=M_PW, num_warps=S['nw'], enable_fp_fusion=False)
    if 'bits_r' not in L: L['bits_r'] = torch.clamp(L['BW'], max=16).to(torch.int32)
    y = _repo_fit()(sc[:N], L['bits_r'], L['WT'], 32, bool((L['BW'] == 2).any()))
    _fdecB2[(N * H,)](ssm, ssm.stride(0), ssm.stride(1), idx, L['BW'], y, H=H, K=K, V=V, num_warps=S['nw'], enable_fp_fusion=False)
    STATS['dec_launch'] += 1
    return o


fused_decode = fused_decode_d
