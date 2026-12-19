"""E-0160 p1 step 1, second form of the repair: code/rep2/fq125.py = code/rep/fq125.py + a decode kernel that keeps O (the rounded part, as the repository's PureWrite does) in vLLM's ssm
slot and the PW queue separately, instead of the logical state O + sum P V^T. No AO recovery by subtraction (the pre-codec noise source measured in rep): AO = a (O - beta k (k^T O)) directly,
read-out o = AO^T q + (bk.q) v + sum_j (R_j.q) V_j, Om = AO + R_0 V_0^T -> repository kernel -> O'. Valid because fused decode replaces vLLM's decode kernel; prompt end stores O with an empty queue (logical == O there)."""
import os, shutil
D = '/SSD/actquant_rloop/E-0160/code/rep2'; os.makedirs(D, exist_ok=True)
src = open('/SSD/actquant_rloop/E-0160/code/rep/fq125.py').read()
NEW = '''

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
'''
open(f'{D}/fq125.py', 'w').write(src + NEW)
shutil.copy('/SSD/actquant_rloop/E-0128/code52/run131.py', f'{D}/run131.py')
import py_compile; py_compile.compile(f'{D}/fq125.py', doraise=True); print('built rep2')
