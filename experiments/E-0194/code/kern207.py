"""kern207.py (step 207, arm V): kern183.py (its text read here, not edited) with a queue length K a row and head, K in 0 .. 8 (KQ int32 [rows, H]), read once in each kernel.
 store   the 8 slots of today, filled from the right: slot 7 = the newest write; an entry leaves into the matrix when it reaches slot ev = 8 - K (slot 0 at K = 8). Slots below ev, and slots not filled yet, have scale 0: they add exactly nothing to a read, to the erase or to the matrix, so the reads need no mask and no count of entries
 leave   the entry of slot ev, aged by this step's erase, goes into the matrix as today; an empty one adds 0. The shift then writes scale 0 below ev
 K = 0   ev = 8: what goes into the matrix is this step's own write, fp8(beta k) fp8(v)', the two vectors a queue would have stored (queue204.py's K = 0); nothing is kept. The read of this step takes the new write exact, as at every K
 CO      constants of the write by queue length: [9, H, 3], row K (NaN where not fitted) in place of [H, 3]
K = 8 everywhere: the arithmetic of kern183.py, number for number (test207.py k8). Cost: one load a program, a few selects, 1 KB of scratch written and read; no launch is added"""
import os as _os
_f=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'kern183.py');_q=open(_f).read()
for _a,_b,_n in(
    # the argument
    ("FX, FM, FA, HL, Wt, md, r, h, pid, TT, scale, LY,\n","FX, FM, FA, HL, Wt, md, r, h, pid, TT, scale, LY, KQ,\n",1),("HL, Wt, MODE, AT, KS, NC, TT, scale, LY,\n","HL, Wt, MODE, AT, KS, NC, TT, scale, LY, KQ,\n",1),("Wt, md, r, h, pid, TT, scale, LY, H, HK,","Wt, md, r, h, pid, TT, scale, LY, KQ, H, HK,",1),
    ("NB, NA, KAP, TAU, LAM, LY,\n","NB, NA, KAP, TAU, LAM, LY, KQ,\n",2),("NB, NA, KAP, TAU, LAM, LY, H, HK,","NB, NA, KAP, TAU, LAM, LY, KQ, H, HK,",1),
    # what goes into the matrix
    ("    r0 = tl.sum(tl.where(jj[:, None] == 0, Rv, 0.0), 0)\n","""    ev = M - tl.load(KQ + pid); k0 = ev == M; vall = tl.arange(0, V)
    nc, ns = _fp8(bk, 0); nv, nw = _fp8(tl.load(Vp + pid * V + vall).to(tl.float32), 0)
    tl.store(sb + 4 * 128 + kk, nc.to(tl.float32) * ns, mask=live & k0 & (kk < K)); tl.store(sb + 128 + vall, nv.to(tl.float32) * nw, mask=live & k0 & (vall < V))
    tl.debug_barrier()
    r0 = tl.where(k0, tl.load(sb + 4 * 128 + kk), tl.sum(tl.where(jj[:, None] == ev, Rv, 0.0), 0))
""",1),
    ("        v0 = tl.sum(tl.where(jj[:, None] == 0, Vb, 0.0), 0)\n","        v0 = tl.where(k0, tl.load(sb + 128 + cc_), tl.sum(tl.where(jj[:, None] == ev, Vb, 0.0), 0))\n",1),
    # the shift
    ("    tl.store(QPS + qs, Rs, mask=sm)\n","    tl.store(QPS + qs, tl.where(jj <= ev, 0.0, Rs), mask=sm)\n",1),("    tl.store(QVS + qs, Vs, mask=sm)\n","    tl.store(QVS + qs, tl.where(jj <= ev, 0.0, Vs), mask=sm)\n",1),
    ("tl.store(QPS + ql, ps * 1.0)","tl.store(QPS + ql, tl.where(k0, 0.0, ps))",1),("tl.store(QVS + ql, vs * 1.0)","tl.store(QVS + ql, tl.where(k0, 0.0, vs))",1),
    # the constants
    ("    ah = tl.load(CO + h * 3); bh = tl.load(CO + h * 3 + 1); ch = tl.load(CO + h * 3 + 2);","    co_ = CO + (tl.load(KQ + pid) * H + h) * 3; ah = tl.load(co_); bh = tl.load(co_ + 1); ch = tl.load(co_ + 2);",1),
    # python side
    ("dm, per, l2, Hk, M, last, only=None, loss=None, K=128, V=128):","dm, per, l2, Hk, M, last, kq, only=None, loss=None, K=128, V=128):",1),
    ("    assert co.shape == (H, 3) and","    assert kq.shape == (m, H) and kq.dtype == torch.int32 and kq.is_contiguous() and M == 8 and co.shape == (9, H, 3) and",1),
    ("tt, K ** -0.5, int(ly)), dict(C, LX=","tt, K ** -0.5, int(ly), kq), dict(C, LX=",1),("float(lam), int(ly)), dict(C, YF=","float(lam), int(ly), kq), dict(C, YF=",1),("'kern183 has the text","'kern207 has the text",1)):
    assert _q.count(_a)==_n,('kern183.py has changed',_q.count(_a),_a);_q=_q.replace(_a,_b)
SRC=_q      # trishim190 (CPU tests) and triton read a kernel's source by its file: the text needs one
_p=_os.path.join(_os.environ.get('KERN207_DIR') or _os.path.join(__import__('tempfile').gettempdir(),f'kern207_{_os.getuid()}'),__import__('hashlib').sha256(_q.encode()).hexdigest()[:16]+'.py')
if not _os.path.exists(_p): _os.makedirs(_os.path.dirname(_p),exist_ok=True);open(f'{_p}.{_os.getpid()}','w').write(_q);_os.replace(f'{_p}.{_os.getpid()}',_p)
exec(compile(_q,_p,'exec'),globals())
