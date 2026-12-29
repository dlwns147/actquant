"""kern285.py (step 285): kern207.py's text (read here, not edited) with the key rows a head keeps: RK int16 [H, 128] = place of a key in the head's order (rk285.npz), KR int32 [rows, H] = r; mk = RK < KR is 1 for a kept key, else 0
 q, k       times mk right after the L2 norm of the whole vector (kl284.py masks the normalised vectors; norming the kept part alone would be another method), so read, erase, new queue entry and write correction see the kept keys only
 scales     the row scale of a dropped key is stored as 0, not as the FP16 floor 6e-8 that _half gives an empty row: at 2 bit no level is 0, so the floor would decode to about 1e-7. Its levels are left out of the sums of a column's scale for the same reason
 _near      a row scale of 0 would give 0 / 0: divided by 1 there (the row is 0, so is its code)
At r = 128 everywhere every factor is 1.0 and every select takes its old side. Cost: 128 loads of int16 and one of int32 a program, no launch"""
import os as _os
_f=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'kern207.py');_t=open(_f).read();_c="SRC=_q      # trishim190";assert _t.count(_c)==1
exec(compile(_t[:_t.index(_c)],_f,'exec'),globals())      # -> _q, the kernels' text of step 207
_mk="    mk = tl.where(tl.load(RK + h * K + kk).to(tl.int32) < tl.load(KR + pid), 1.0, 0.0)\n"
for _a,_b,_n in(("LY, KQ","LY, KQ, RK, KR",6),
    ("beta = tl.load(Bp + pid).to(tl.float32)\n    bk = beta * k\n","beta = tl.load(Bp + pid).to(tl.float32)\n"+_mk+"    q = q * mk; k = k * mk\n    bk = beta * k\n",1),
    ("    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); bk = tl.load(Bp + pid).to(tl.float32) * k\n",_mk+"    k = k * mk\n    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); bk = tl.load(Bp + pid).to(tl.float32) * k\n",1),
    ("def _fit(x, w, rr, K:","def _fit(x, w, rr, mk, K:",1),("    vq = rr * z\n","    vq = rr * z * mk[:, None]\n",1),("_fit(om, w, rg[:, None], K, BC)","_fit(om, w, rg[:, None], mk, K, BC)",1),("_fit(om2, w, rfv[:, None], K, BC)","_fit(om2, w, rfv[:, None], mk, K, BC)",1),
    ("+ cb, rg.to(tl.float16))","+ cb, (rg * mk).to(tl.float16))",1),("rfv.to(tl.float16), mask","(rfv * mk).to(tl.float16), mask",1),
    ("yy = tl.div_rn(tl.div_rn(y, rr), c)","yy = tl.div_rn(tl.div_rn(y, tl.where(rr != 0, rr, 1.0)), c)",1),
    ("Hk, M, last, kq, only=None","Hk, M, last, kq, rk, kr, only=None",1),("    assert kq.shape == (m, H) and","    assert rk.shape == (H, K) and rk.dtype == torch.int16 and rk.is_contiguous() and kr.shape == (m, H) and kr.dtype == torch.int32 and kr.is_contiguous()\n    assert kq.shape == (m, H) and",1),
    ("int(ly), kq)","int(ly), kq, rk, kr)",2),("'kern207 has the text","'kern285 has the text",1)):
    assert _q.count(_a)==_n,('kern207.py has changed',_q.count(_a),_a);_q=_q.replace(_a,_b)
SRC=_q      # as kern207.py: Triton reads a kernel's source by its file
_p=_os.path.join(_os.environ.get('KERN207_DIR') or _os.path.join(__import__('tempfile').gettempdir(),f'kern207_{_os.getuid()}'),__import__('hashlib').sha256(_q.encode()).hexdigest()[:16]+'.py')
if not _os.path.exists(_p): _os.makedirs(_os.path.dirname(_p),exist_ok=True);open(f'{_p}.{_os.getpid()}','w').write(_q);_os.replace(f'{_p}.{_os.getpid()}',_p)
exec(compile(_q,_p,'exec'),globals())
