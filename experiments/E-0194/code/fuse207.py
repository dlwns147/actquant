"""fuse207.py (step 207, arm V): state183.py (its text read here, not edited) launching kern207.py: every launch of a layer gets X.kq[j] (int32 [rows, H], queue length of a head) and the store's constants by queue length X.cq[store, j] ([9, H, 3]) of state207.py. Only a driver on state207.py is served; the row-gate path (joint179p) and the old kernels know no K and are refused. Switched on by go207.py"""
import os as _os
_f=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'state183.py');_q=open(_f).read()
for _a,_b,_n in((", d170, kern183 as Q\n",", d170, kern207 as Q\n",1),
    ("def go(L, d, inp, o, Y, mode, at, ks, tt, ly, co, cs, kap, tau, ut, st, lam, dm, per, l2, Hk, M, only=None, loss=None):","def go(L, d, inp, o, Y, mode, at, ks, tt, ly, co, cs, kap, tau, ut, st, lam, dm, per, l2, Hk, M, only=None, loss=None, kq=None):",1),
    ("per, l2, Hk, M, last(ly), only, loss): N['launches']","per, l2, Hk, M, last(ly), kq, only, loss): N['launches']",1),
    ("inp, o, Y, w.d[j]['mode'], T, ks, R.TT, j, w.co[j], w.cs[j],","inp, o, Y, w.d[j]['mode'], T, ks, R.TT, j, S8.X.cq[ks, j], w.cs[j],",1),("l2, Hk, MM, only, loss(ks, j))","l2, Hk, MM, only, loss(ks, j), S8.X.kq[j])",1),
    ("T, 0, R.TT, j, *C.CS[j], C.KAP,","T, 0, R.TT, j, S8.X.cq[0, j], C.CS[j][1], C.KAP,",1),("l2, Hk, MM, None, loss(0, j))","l2, Hk, MM, None, loss(0, j), S8.X.kq[j])",1),
    ("    p = dict(P); P.clear();","    raise AssertionError('fuse207: a coded write outside state207.py, whose queue length is not known'); p = dict(P); P.clear();",1),
    ("    m = sys.modules.get('state158')\n    if m is not None and not hasattr(m, 'step183'): m.step183 = m.step158 = direct(m, lambda j: (), lambda j, m=m: m.X.hb[j].view(torch.uint8)); take(m)\n","",1),("sys.modules.get('state179')","sys.modules.get('state207')",1)):
    assert _q.count(_a)==_n,('state183.py has changed',_q.count(_a),_a);_q=_q.replace(_a,_b)
exec(compile(_q,'fuse207(state183.py)','exec'),globals())
