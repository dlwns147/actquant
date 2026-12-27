"""kern158.py (step 158): the four kernels of a state step with a gate PER HEAD. Text of gdn126s._sts (E-0184/codeq), cmp191k._m0 / _comp (E-0191/code), gdn190r._rsr (E-0190/codeq) with ONE change in each: MODE is read at pid = row * H + head, not at the row
(MODE is int32 [rows, H]). Nothing else differs; same() proves it against the files in use whenever install() runs. A head whose gate is not wanted loops 0 times over the blocks, as a row did.
The queue shift of _sts ignores the gate, as before: both stores shift the queue of every head at every step."""
import triton
import triton.language as tl
from gdn98k import _fp8, _half
from gdn126s import _dec, _dith, _enc, _pack, _unpack
from cmp191k import _block


@triton.jit
def _sts(Qp, Kp, Vp, Gp, Bp, O, META, CODES, C32, AUX, AUX32, NB, NA, QP, QPS, QV, QVS, X, HL, Wt, MODE, scale,
         H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr,
         L2: tl.constexpr, CB: tl.constexpr, NC: tl.constexpr, BC: tl.constexpr, QSH: tl.constexpr = 1, CHK: tl.constexpr = 0,
         FQ: tl.constexpr = 0, FD: tl.constexpr = 0, DX: tl.constexpr = 0, WP: tl.constexpr = 0, RC: tl.constexpr = 0, MSEL: tl.constexpr = -1, SP: tl.constexpr = 0, DM: tl.constexpr = 0, TT=None, SB=None, LY=0):
    i = tl.program_id(0)
    r = i // NC; h = tl.load(HL + i % NC)
    pid = r * H + h
    co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2)
    kk = tl.arange(0, K)
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co; xbase = pid.to(tl.int64) * K * V
    hk = r * HK + h // REP
    q = tl.load(Qp + hk * K + kk).to(tl.float32); k = tl.load(Kp + hk * K + kk).to(tl.float32)
    if L2:
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * scale
    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); beta = tl.load(Bp + pid).to(tl.float32)
    bk = beta * k
    NBK = V // CB
    if DM:      # E-0170: encode count of this row (uint32), previous count for the decode, sequence seed, key base (layer, head)
        te = tl.load(TT + r).to(tl.uint32); tp = te - 1; seedv = tl.load(SB + r).to(tl.uint32); kbase = ((LY * 64 + h) * 128).to(tl.uint32)
    else:
        te = 0; tp = 0; seedv = 0; kbase = 0
    if MSEL >= 0:      # p10 K3-LS20: only rows whose mode (MODE[r]: 0 = fp32 phase, 1 = S plan) equals MSEL run; the others loop 0 times
        NBK = tl.where(tl.load(MODE + pid) == MSEL, V // CB, 0)
    if BC == 32:
        a32 = abase // 2
        for cb in range(0, NBK):
            cc_ = cb * CB + tl.arange(0, CB); off2 = kk[:, None] * V + cc_[None, :]
            s = tl.load(AUX32 + a32 + off2)
            v_ = tl.load(Vp + pid * V + cc_).to(tl.float32)
            st = s * a
            kv = tl.sum(st * k[:, None], 0)
            delta = (v_ - kv) * beta
            st = st + k[:, None] * delta[None, :]
            o = tl.sum(st * q[:, None], 0)
            tl.store(O + pid * V + cc_, o.to(tl.bfloat16))
            tl.store(AUX32 + a32 + off2, st)
    else:
        jj = tl.arange(0, M); qr = (r * M + jj) * H + h
        P = tl.load(QP + qr[:, None] * K + kk[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + qr)[:, None]
        Ap = a * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None])
        Rc, Rs = _fp8(Ap, 1)
        Rv = Rc.to(tl.float32) * Rs[:, None]
        cj = tl.sum((Rv - Ap) * q[None, :], 1)
        r0 = tl.sum(tl.where(jj[:, None] == 0, Rv, 0.0), 0)
        if FQ and BC != 16:
            pk = tl.sum(k[None, :] * P, 1); pq = tl.sum(q[None, :] * P, 1); kq = tl.sum(k * q, 0)
        if BC != 16 and BC != 2:
            w = tl.load(Wt + h * K + kk)
            rs = tl.zeros([K], tl.float32)
            if SP:
                omk = tl.zeros([K, CB], tl.float32)
        for cb in range(0, NBK):
            cc_ = cb * CB + tl.arange(0, CB); off2 = kk[:, None] * V + cc_[None, :]
            x = _dec(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, WP, DM if BC == 2 else 0, tp, seedv, kbase)
            v_ = tl.load(Vp + pid * V + cc_).to(tl.float32)
            Vb = tl.load(QV + qr[:, None] * V + cc_[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS + qr)[:, None]
            t = tl.sum(k[:, None] * x, 0)
            if FQ and BC != 16:
                kv = a * (t + tl.sum(pk[:, None] * Vb, 0))
                delta = (v_ - kv) * beta
                o = a * (tl.sum(q[:, None] * x, 0) + tl.sum(pq[:, None] * Vb, 0)) + delta * kq
            else:
                s = x
                for j in tl.static_range(M):
                    qi = (r * M + j) * H + h
                    p = tl.load(QP + qi * K + kk).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + qi)
                    vj = tl.load(QV + qi * V + cc_).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS + qi)
                    s = s + p[:, None] * vj[None, :]
                st = s * a
                kv = tl.sum(st * k[:, None], 0)
                delta = (v_ - kv) * beta
                st = st + k[:, None] * delta[None, :]
                o = tl.sum(st * q[:, None], 0)
            dl = tl.sum(cj[:, None] * Vb, 0)
            o = o.to(tl.bfloat16).to(tl.float32) + dl
            om = a * (x - bk[:, None] * t[None, :])
            v0 = tl.sum(tl.where(jj[:, None] == 0, Vb, 0.0), 0)
            om = om + r0[:, None] * v0[None, :]
            tl.store(O + pid * V + cc_, o.to(tl.bfloat16))
            if BC == 16:
                tl.store(AUX + abase + off2, st.to(tl.float16))
            elif BC == 2:
                if CHK:
                    tl.store(X + xbase + off2, om)
                _enc(om, tl.load(Wt + h * K + kk), om, CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, FD, DX, WP, 0, DM, te, seedv, kbase)
            else:
                if CHK or not RC:
                    tl.store(X + xbase + off2, om)
                rs = rs + tl.sum(tl.abs(om), 1)
                if SP:
                    omk = om
        if BC != 16 and BC != 2:
            tl.debug_barrier()
            rfv = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(rs * (1.0 / V), 1e-20), w)))
            if SP:        # p10: CB == V, one block: O' stays in registers, the row factor is the K-wise sum over the whole V extent, codes are read once
                if NBK > 0:
                    _enc(omk, w, rfv, CODES, C32, AUX, cbase, abase, kk, tl.arange(0, CB), 0, K, V, CB, BC, FD, DX, WP, 1)
                    tl.debug_barrier()
                    tl.store(AUX + abase + kk, rfv.to(tl.float16))
            for cb in range(0, 0 if SP else NBK):
                cc_ = cb * CB + tl.arange(0, CB)
                if RC:
                    x2 = _dec(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, WP)
                    Vb2 = tl.load(QV + qr[:, None] * V + cc_[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS + qr)[:, None]
                    # k reloaded (same ops -> same values): reusing k / bk here trips Triton's RemoveLayoutConversions (dominance error, CHK = 0)
                    kx = tl.load(Kp + hk * K + kk).to(tl.float32)
                    if L2:
                        kx = kx * (1.0 / tl.sqrt(tl.sum(kx * kx, 0) + 1e-6))
                    bkx = beta * kx
                    t2 = tl.sum(kx[:, None] * x2, 0)
                    om1 = a * (x2 - bkx[:, None] * t2[None, :])
                    v02 = tl.sum(tl.where(jj[:, None] == 0, Vb2, 0.0), 0)
                    om2 = om1 + r0[:, None] * v02[None, :]
                else:
                    om2 = tl.load(X + xbase + kk[:, None] * V + cc_[None, :])
                _enc(om2, w, rfv, CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, FD, DX, WP, RC)
            if RC and not SP:
                tl.debug_barrier()
                tl.store(AUX + abase + kk, rfv.to(tl.float16))
        if QSH:
            vall = tl.arange(0, V)
            Vc = tl.load(QV + qr[:, None] * V + vall[None, :]); Vs = tl.load(QVS + qr)
            pc, ps = _fp8(beta * k, 0)
            vc, vs = _fp8(tl.load(Vp + pid * V + vall).to(tl.float32), 0)
            live = 0.0 if BC == 16 else 1.0
            tl.debug_barrier()
            sm = (jj >= 1)
            qs = (r * M + jj - 1) * H + h
            tl.store(QP + qs[:, None] * K + kk[None, :], Rc.to(tl.uint8, bitcast=True), mask=sm[:, None] & (kk[None, :] < K))
            tl.store(QPS + qs, Rs, mask=sm)
            tl.store(QV + qs[:, None] * V + vall[None, :], Vc, mask=sm[:, None] & (vall[None, :] < V))
            tl.store(QVS + qs, Vs, mask=sm)
            ql = (r * M + M - 1) * H + h
            tl.store(QP + ql * K + kk, pc.to(tl.uint8, bitcast=True)); tl.store(QPS + ql, ps * live)
            tl.store(QV + ql * V + vall, vc.to(tl.uint8, bitcast=True)); tl.store(QVS + ql, vs * live)


@triton.jit
def _m0(CODES, C32, AUX, Y, META, HL, MODE, TT, NB, NA, LY, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, NC: tl.constexpr, BC: tl.constexpr, DM: tl.constexpr):
    i = tl.program_id(0); r = i // NC; h = tl.load(HL + i % NC); pid = r * H + h; kk = tl.arange(0, K)
    abase = r.to(tl.int64) * NA + tl.load(META + h * 4 + 2); cbase = r.to(tl.int64) * NB + tl.load(META + h * 4 + 1); yb = pid.to(tl.int64) * K * V
    tp = tl.load(TT + r).to(tl.uint32) - 1; kbase = ((LY * 64 + h) * 128).to(tl.uint32)
    for cb in range(0, tl.where(tl.load(MODE + pid) >= 2, V // 32, 0)):
        cc_ = cb * 32 + tl.arange(0, 32)
        tl.store(Y + yb + kk[:, None] * V + cc_[None, :], _dec(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, 32, BC, 1, DM, tp, tp, kbase))


@triton.jit
def _comp(CODES, C32, AUX, X, Y, Kp, Gp, Bp, CO, CS, META, HL, MODE, TT, NB, NA, KAP, TAU, LY,
          H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, NC: tl.constexpr, BC: tl.constexpr, DM: tl.constexpr, L2: tl.constexpr):
    qm: tl.constexpr = 3.0 if BC == 2 else float((1 << (BC - 1)) - 1)
    i = tl.program_id(0); r = i // NC; h = tl.load(HL + i % NC); pid = r * H + h; kk = tl.arange(0, K)
    abase = r.to(tl.int64) * NA + tl.load(META + h * 4 + 2); cbase = r.to(tl.int64) * NB + tl.load(META + h * 4 + 1); xb = pid.to(tl.int64) * K * V
    te = tl.load(TT + r).to(tl.uint32); kbase = ((LY * 64 + h) * 128).to(tl.uint32); live = tl.load(MODE + pid) >= 2; NBK = tl.where(live, V // 32, 0)
    k = tl.load(Kp + (r * HK + h // REP) * K + kk).to(tl.float32)
    if L2:
        k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); bk = tl.load(Bp + pid).to(tl.float32) * k
    ah = tl.load(CO + h * 3); bh = tl.load(CO + h * 3 + 1); ch = tl.load(CO + h * 3 + 2)
    num = tl.zeros([K], tl.float32); den = tl.zeros([K], tl.float32); chg = tl.zeros([K], tl.float32); c2 = tl.zeros([K], tl.float32); ps = tl.zeros([K], tl.float32)
    for cb in range(0, NBK):
        cc_ = cb * 32 + tl.arange(0, 32)
        x, xn, z0, z1, d0, d1 = _block(CODES, C32, AUX, X, Y, k, a, bk, 1.0, ah, bh, ch, KAP, cbase, abase, xb, kbase, te, kk, cc_, cb, K, V, BC, DM)
        num += tl.sum(d1 * x, 1); den += tl.sum(x * x, 1); chg += tl.sum(tl.where(z1 != z0, 1.0, 0.0), 1); c2 += tl.sum((xn - x) * (xn - x), 1); ps += tl.sum((d1 - d0) * (xn - x), 1)
    hit = tl.sum(num, 0) > (1.0 + TAU) * tl.sum(den, 0)
    f = tl.where(hit, 0.0, 1.0)
    tl.debug_barrier()
    for cb in range(0, NBK):
        cc_ = cb * 32 + tl.arange(0, 32)
        x, xn, z0, z1, d0, d1 = _block(CODES, C32, AUX, X, Y, k, a, bk, f, ah, bh, ch, KAP, cbase, abase, xb, kbase, te, kk, cc_, cb, K, V, BC, DM)
        if BC == 2:
            off = ((z1 + 3.0) * 0.5).to(tl.int32)
        else:
            off = (z1 + qm).to(tl.int32)
        tl.debug_barrier()
        _pack(off, CODES, C32, cbase, kk, cc_, cb, K, V, 32, BC, 1)
        tl.store(X + xb + kk[:, None] * V + cc_[None, :], xn)
    sb = CS + pid * 5
    tl.store(sb, tl.load(sb) + tl.where(live, 1.0, 0.0)); tl.store(sb + 1, tl.load(sb + 1) + tl.where(live & hit, 1.0, 0.0)); tl.store(sb + 2, tl.load(sb + 2) + f * tl.sum(chg, 0) * (1.0 / (K * V)))
    tl.store(sb + 3, tl.load(sb + 3) + f * tl.sum(c2, 0)); tl.store(sb + 4, tl.load(sb + 4) + f * tl.sum(ps, 0))


@triton.jit
def _rsr(CODES, C32, AUX, X, META, HL, MODE, TT, UT, ST, NB, NA, LAM, LY,
         H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, NC: tl.constexpr, BC: tl.constexpr, DM: tl.constexpr):
    i = tl.program_id(0)
    r = i // NC; h = tl.load(HL + i % NC); pid = r * H + h
    md = tl.load(MODE + pid)
    co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2)
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co; xbase = pid.to(tl.int64) * K * V
    cc_ = tl.arange(0, V)
    te = tl.load(TT + r).to(tl.uint32); kbase = ((LY * 64 + h) * 128).to(tl.uint32)
    ub = ((md - 2) * H + h) * K * 9
    NJ = tl.where(md >= 2, K, 0)
    qm: tl.constexpr = 3.0 if BC == 2 else float((1 << (BC - 1)) - 1)
    du: tl.constexpr = 2.0 if BC == 2 else 1.0
    if BC == 2:
        c = tl.load(AUX + abase + K * V // 32 + cc_).to(tl.float32)
    else:
        c = tl.load(AUX + abase + K + cc_).to(tl.float32)
    z0 = tl.zeros([V], tl.float32); z1 = tl.zeros([V], tl.float32); z2 = tl.zeros([V], tl.float32); z3 = tl.zeros([V], tl.float32)
    z4 = tl.zeros([V], tl.float32); z5 = tl.zeros([V], tl.float32); z6 = tl.zeros([V], tl.float32); z7 = tl.zeros([V], tl.float32)
    nf = tl.zeros([V], tl.float32); s0 = tl.zeros([V], tl.float32); s1 = tl.zeros([V], tl.float32)
    for j in range(0, NJ):
        x = tl.load(X + xbase + j * V + cc_)
        kj = tl.arange(0, 1) + j
        code = tl.reshape(_unpack(CODES, C32, cbase, kj, cc_, 0, 1, V, V, BC, 1), [V])
        if BC == 2:
            rr = tl.load(AUX + abase + j * (V // 32) + cc_ // 32).to(tl.float32)
            z = code * 2 - 3
        else:
            rr = tl.load(AUX + abase + j).to(tl.float32)
            z = code - qm
        sp = rr * c
        if BC == 2 and DM:
            key = ((kbase + j) * 128 + cc_).to(tl.uint32)
            dd = _dith(DM, te, 0, key)
            e0 = sp * tl.minimum(tl.maximum(z - 2 * dd, -3.0), 3.0) - x
        else:
            e0 = sp * z - x
        zn = z + du * tl.where((e0 < 0) == (sp > 0), 1.0, -1.0)
        if BC == 2 and DM:
            e1 = sp * tl.minimum(tl.maximum(zn - 2 * dd, -3.0), 3.0) - x
        else:
            e1 = sp * zn - x
        ok = (tl.abs(zn) <= qm) & (sp != 0) & (e0 != 0)
        D = e1 * e1 - e0 * e0; dl = e1 - e0
        b = UT + ub + j * 9
        u0 = tl.load(b); u1 = tl.load(b + 1); u2 = tl.load(b + 2); u3 = tl.load(b + 3); u4 = tl.load(b + 4); u5 = tl.load(b + 5); u6 = tl.load(b + 6); u7 = tl.load(b + 7); un = tl.load(b + 8)
        dot = z0 * u0; dot = dot + z1 * u1; dot = dot + z2 * u2; dot = dot + z3 * u3; dot = dot + z4 * u4; dot = dot + z5 * u5; dot = dot + z6 * u6; dot = dot + z7 * u7
        f = ok & ((dot * ((2 * LAM) * dl) + (tl.maximum(D, 0.0) + (LAM * D) * un)) < 0)
        e = tl.where(f, e0 + dl, e0)
        z0 = tl.fma(e, u0, z0); z1 = tl.fma(e, u1, z1); z2 = tl.fma(e, u2, z2); z3 = tl.fma(e, u3, z3)
        z4 = tl.fma(e, u4, z4); z5 = tl.fma(e, u5, z5); z6 = tl.fma(e, u6, z6); z7 = tl.fma(e, u7, z7)
        nf = nf + tl.where(f, 1.0, 0.0); s0 = s0 + e0 * e0; s1 = s1 + e * e
        zz = tl.where(f, zn, z)
        if BC == 2:
            off = ((zz + 3.0) * 0.5).to(tl.int32)
        else:
            off = (zz + qm).to(tl.int32)
        _pack(tl.reshape(off, [1, V]), CODES, C32, cbase, kj, cc_, 0, 1, V, V, BC, 1)
    sb = ST + pid * 3; live = md >= 2
    a0 = tl.load(sb, mask=live, other=0.0); a1 = tl.load(sb + 1, mask=live, other=0.0); a2 = tl.load(sb + 2, mask=live, other=0.0)
    tl.store(sb, a0 + tl.sum(nf, 0) * (1.0 / (K * V)), mask=live); tl.store(sb + 1, a1 + tl.sum(s0, 0), mask=live); tl.store(sb + 2, a2 + tl.sum(s1, 0), mask=live)


NAMES = dict(gdn126s=('_sts',), cmp191k=('_m0', '_comp'), gdn190r=('_rsr',))


def same():
    """the text here = the text of the kernels in use, but for the gate"""
    import sys, re
    mine = open(__file__).read(); cut = lambda s, n: re.split(r'\n\n\n', s[s.index('@triton.jit\ndef ' + n + '('):])[0].rstrip()
    for m, ns in NAMES.items():
        src = open(sys.modules[m].__file__).read()
        for n in ns: a, b = cut(src, n), cut(mine, n); assert a.count('MODE + r') == 1 and a.replace('MODE + r', 'MODE + pid') == b, ('kernel changed', m, n)


def install():
    """from here on every launcher (gdn126s.step, cmp191k.m0 / comp, gdn190r.step) needs a mode of shape [rows, H]"""
    import sys
    same()
    for m, ns in NAMES.items():
        for n in ns: setattr(sys.modules[m], n, globals()[n])
