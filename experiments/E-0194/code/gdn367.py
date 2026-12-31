"""gdn367.py (step 367): the state step of gdn126s.py (E-0187/codeq, 1 program = row x head, PW queue of 8 FP8 pairs) with the state code of 2611.38968 (asym367.py) in place of the GGA code. Real codes: d['codes'] as before (2,048 b bytes a head), d['asz'] [rows, H, 128, 2] FP32 = scale, zero of every matrix row.
Queue, read, exact terms and their order are gdn126s._sts's lines with the switches the arms run with (WP 1, FQ 1, FD 0, DX 0, RC 0). Pass 1: old codes decoded, oldest pair merged, new matrix to the scratch X, min and max of each row. Pass 2: X coded. So X holds what was coded, and codes = fake_quant(X) can be asked at any time.
PRE 1 (tests): only pass 2, X as given. MUL: asym367.product()"""
import torch,triton,triton.language as tl
from triton.language.extra import libdevice
from gdn98k import _fp8
from gdn126s import _unpack,_pack
@triton.jit
def _sasym(Qp,Kp,Vp,Gp,Bp,O,META,CODES,C32,SZ,NB,QP,QPS,QV,QVS,X,MODE,scale,H:tl.constexpr,HK:tl.constexpr,REP:tl.constexpr,K:tl.constexpr,V:tl.constexpr,M:tl.constexpr,L2:tl.constexpr,CB:tl.constexpr,BC:tl.constexpr,MUL:tl.constexpr,PRE:tl.constexpr):
    pid = tl.program_id(0); r = pid // H; h = pid % H
    co = tl.load(META + h * 4 + 1); kk = tl.arange(0, K)
    cbase = r.to(tl.int64) * NB + co; xbase = pid.to(tl.int64) * K * V; sbase = pid.to(tl.int64) * K * 2
    on = tl.load(MODE + r) == 1
    NBK = tl.where(on, V // CB, 0)
    QMAX: tl.constexpr = float((1 << BC) - 1)
    INV: tl.constexpr = 1.0 / QMAX
    hi = tl.zeros([K], tl.float32) - float('inf'); nlo = tl.zeros([K], tl.float32) - float('inf')      # nlo = largest -x = -min
    if PRE:
        for cb in range(0, NBK):
            xx = tl.load(X + xbase + kk[:, None] * V + (cb * CB + tl.arange(0, CB))[None, :])
            hi = tl.maximum(hi, tl.max(xx, 1)); nlo = tl.maximum(nlo, tl.max(-xx, 1))
    else:
        hk = r * HK + h // REP
        q = tl.load(Qp + hk * K + kk).to(tl.float32); k = tl.load(Kp + hk * K + kk).to(tl.float32)
        if L2:
            q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
        q = q * scale
        a = tl.exp(tl.load(Gp + pid).to(tl.float32)); beta = tl.load(Bp + pid).to(tl.float32)
        bk = beta * k
        jj = tl.arange(0, M); qr = (r * M + jj) * H + h
        P = tl.load(QP + qr[:, None] * K + kk[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + qr)[:, None]
        Ap = a * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None])
        Rc, Rs = _fp8(Ap, 1)
        Rv = Rc.to(tl.float32) * Rs[:, None]
        cj = tl.sum((Rv - Ap) * q[None, :], 1)
        r0 = tl.sum(tl.where(jj[:, None] == 0, Rv, 0.0), 0)
        pk = tl.sum(k[None, :] * P, 1); pq = tl.sum(q[None, :] * P, 1); kq = tl.sum(k * q, 0)
        s0 = tl.load(SZ + sbase + kk * 2); z0 = tl.load(SZ + sbase + kk * 2 + 1)
        for cb in range(0, NBK):
            cc_ = cb * CB + tl.arange(0, CB)
            x = (_unpack(CODES, C32, cbase, kk, cc_, cb, K, V, CB, BC, 1) - z0[:, None]) * s0[:, None]
            v_ = tl.load(Vp + pid * V + cc_).to(tl.float32)
            Vb = tl.load(QV + qr[:, None] * V + cc_[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS + qr)[:, None]
            t = tl.sum(k[:, None] * x, 0)
            kv = a * (t + tl.sum(pk[:, None] * Vb, 0))
            delta = (v_ - kv) * beta
            o = a * (tl.sum(q[:, None] * x, 0) + tl.sum(pq[:, None] * Vb, 0)) + delta * kq
            dl = tl.sum(cj[:, None] * Vb, 0)
            o = o.to(tl.bfloat16).to(tl.float32) + dl
            om = a * (x - bk[:, None] * t[None, :])
            v0 = tl.sum(tl.where(jj[:, None] == 0, Vb, 0.0), 0)
            om = om + r0[:, None] * v0[None, :]
            tl.store(O + pid * V + cc_, o.to(tl.bfloat16))
            tl.store(X + xbase + kk[:, None] * V + cc_[None, :], om)
            hi = tl.maximum(hi, tl.max(om, 1)); nlo = tl.maximum(nlo, tl.max(-om, 1))
    tl.debug_barrier()
    if MUL:
        s = (hi + nlo) * INV
    else:
        s = tl.div_rn(hi + nlo, QMAX)
    s = tl.maximum(s, 1e-8)
    z = libdevice.rint(tl.div_rn(nlo, s))
    for cb in range(0, NBK):
        cc2 = cb * CB + tl.arange(0, CB)
        y = tl.load(X + xbase + kk[:, None] * V + cc2[None, :])
        c = tl.minimum(tl.maximum(libdevice.rint(tl.div_rn(y, s[:, None])) + z[:, None], 0.0), QMAX)
        _pack(c.to(tl.int32), CODES, C32, cbase, kk, cc2, cb, K, V, CB, BC, 1)
    tl.store(SZ + sbase + kk * 2, s, mask=on & (kk < K)); tl.store(SZ + sbase + kk * 2 + 1, z, mask=on & (kk < K))
    if not PRE:
        vall = tl.arange(0, V)
        Vc = tl.load(QV + qr[:, None] * V + vall[None, :]); Vs = tl.load(QVS + qr)
        pc, ps = _fp8(beta * k, 0)
        vc, vs = _fp8(tl.load(Vp + pid * V + vall).to(tl.float32), 0)
        tl.debug_barrier()
        sm = (jj >= 1)
        qs = (r * M + jj - 1) * H + h
        tl.store(QP + qs[:, None] * K + kk[None, :], Rc.to(tl.uint8, bitcast=True), mask=sm[:, None] & (kk[None, :] < K))
        tl.store(QPS + qs, Rs, mask=sm)
        tl.store(QV + qs[:, None] * V + vall[None, :], Vc, mask=sm[:, None] & (vall[None, :] < V))
        tl.store(QVS + qs, Vs, mask=sm)
        ql = (r * M + M - 1) * H + h
        tl.store(QP + ql * K + kk, pc.to(tl.uint8, bitcast=True)); tl.store(QPS + ql, ps)
        tl.store(QV + ql * V + vall, vc.to(tl.uint8, bitcast=True)); tl.store(QVS + ql, vs)
NW={2:2,3:4,4:2,6:4,8:2}      # as the arms' kernels (auto_max)
def launch(qc,kc,vc,gc,bc,o,L,d,X,l2,m,Hh,Hk,DK,DV,MM,mode,b,mul,pre=0):
    """-> grid, positional, named arguments"""
    assert L.NB%4==0 and all(t.is_contiguous() for t in(d['codes'],d['asz'],X)) and d['asz'].dtype==X.dtype==torch.float32 and X.shape[0]>=m and L.H==Hh
    return (m*Hh,),(qc,kc,vc,gc,bc,o,L.meta,d['codes'],d['codes'].view(torch.int32),d['asz'],L.NB,d['qp'],d['qps'],d['qv'],d['qvs'],X,mode,DK**-.5),dict(H=Hh,HK=Hk,REP=Hh//Hk,K=DK,V=DV,M=MM,L2=int(bool(l2)),CB=32,BC=b,MUL=int(mul),PRE=pre,num_warps=NW[b],enable_fp_fusion=False)
def step(*a,**k): g,p,q=launch(*a,**k);_sasym[g](*p,**q);return a[5]
