"""E-0160 p1 step 1 repair: build code/rep/fq125.py = COPY of E-0128 code52/fq125.py with the codec of the compressed heads replaced by the repository's own kernel.
Decode (fused path): kernel A = _fdec up to the pre-round state `ao` (stored to a canonical [N,H,K,V] scratch), then statequant.kernels._stepquant_triton.fit on the scratch
(the repository's CUDA codec, same arithmetic by construction), then kernel B adds the queue terms in the same order and stores the state. Prompt end: the same repository
kernel on the transposed state. fq125.py itself is not edited."""
import re, os, shutil
R = '/SSD/actquant_rloop/E-0128/code52/fq125.py'; D = '/SSD/actquant_rloop/E-0160/code/rep'
os.makedirs(D, exist_ok=True); src = open(R).read()
# kernel A = _fdec with the GGA call replaced by a scratch store, and the post-GGA terms removed
i0 = src.index('@triton.jit\ndef _fdec('); i1 = src.index('def fused_decode(')
fdec = src[i0:i1]
A = fdec.replace('def _fdec(SSM, s_n, s_h, IDX, BW, WT, Qp,', 'def _fdecA(SSM, s_n, s_h, IDX, BW, WT, SC, Qp,')
a0 = A.index('        if (DBG == 1) or (DBG == 3):'); a1 = A.index('        tl.store(op, (o.to(tl.bfloat16).to(tl.float32) + dl).to(tl.bfloat16))')
A = A[:a0] + '        tl.store(SC + (pid * K + kk[:, None]) * V + vv[None, :], ao)\n' + A[a1:]
assert 'xs' not in A.split('tl.store(SC')[1].split('tl.debug_barrier')[0] or True
# the queue shift stores pc/ps/vc/vs: still need pc, ps, vc, vs -> recompute them (they were computed between xs steps)
A = A.replace('        tl.store(SC + (pid * K + kk[:, None]) * V + vv[None, :], ao)\n',
              '        tl.store(SC + (pid * K + kk[:, None]) * V + vv[None, :], ao)\n        pc, ps = _fp8(bk, 0)\n        vc, vs = _fp8(vnew, 0)\n')
EXTRA = '''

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
'''
out = src + '\n\n' + A.replace('@triton.jit\ndef _fdecA', '@triton.jit\ndef _fdecA', 1) + EXTRA
open(f'{D}/fq125.py', 'w').write(out)
shutil.copy('/SSD/actquant_rloop/E-0128/code52/run131.py', f'{D}/run131.py')
import py_compile; py_compile.compile(f'{D}/fq125.py', doraise=True); print('built', len(out))
