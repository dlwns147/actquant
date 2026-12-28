"""kern210.py (step 210, arm T): kern183.py (its text read here, not edited) where the subtractive quad dither of the 2-bit codec also acts at 3 bit, when D3 is on. Unit = one step of the grid (2 bit: the step is 2, hence 2 d there):
  encode  z = clamp(rint(y + d), +-3), y = x / (rf c), d = quad phase of the count of this encode      decode  x = rf c clamp(z - d, +-3), d of the count before (the phase it was encoded with)
In the write: decode of the old matrix (both passes of _b1, _b2, its row loop), nearest level with and without the correction, brake, alternative level of RSR. Scales are fitted without the dither, as at 2 bit
D3 = False: every launch and every branch taken is kern183.py's"""
import os as _os
from d210 import _put
D3=False
_f=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'kern183.py');_q=open(_f).read()
_D='''@triton.jit
def _dec3(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K: tl.constexpr, V: tl.constexpr, CB: tl.constexpr, WP: tl.constexpr, DM: tl.constexpr, tp, kbase):
    """stored 3-bit matrix, block cb, dither of count tp taken off"""
    z = _unpack(CODES, C32, cbase, kk, cc_, cb, K, V, CB, 3, WP) - 3
    dd = _dith(DM, tp, 0, ((kbase + kk[:, None]) * 128 + cc_[None, :]).to(tl.uint32))
    return (tl.load(AUX + abase + kk).to(tl.float32)[:, None] * tl.load(AUX + abase + K + cc_).to(tl.float32)[None, :]) * tl.minimum(tl.maximum(z - dd, -3.0), 3.0)


'''
_A='CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, '
for _a,_b,_n in(
    ("@triton.jit\ndef _b1(",_D+"@triton.jit\ndef _b1(",1),
    (f"        x = _dec({_A}BC, WP, DM, tp, tp, kbase)\n",f"        if BC == 3 and DM:\n            x = _dec3({_A}WP, DM, tp, kbase)\n        else:\n            x = _dec({_A}BC, WP, DM, tp, tp, kbase)\n",1),
    (f"            x2 = _dec({_A}BC, WP)\n",f"            if BC == 3 and DM:\n                x2 = _dec3({_A}WP, DM, tp, kbase)\n            else:\n                x2 = _dec({_A}BC, WP)\n",1),
    ("        z = tl.minimum(tl.maximum(2 * tl.floor((yy + 2 * dd) * 0.5) + 1, -3.0), 3.0)\n    else:\n","        z = tl.minimum(tl.maximum(2 * tl.floor((yy + 2 * dd) * 0.5) + 1, -3.0), 3.0)\n    elif BC == 3 and DM:\n        yy = tl.where(sp != 0, tl.div_rn(y, sp), 0.0)\n        z = tl.minimum(tl.maximum(libdevice.rint(yy + dd), -3.0), 3.0)\n    else:\n",1),
    ("        return sp * tl.minimum(tl.maximum(z - 2 * dd, -3.0), 3.0)\n    else:\n","        return sp * tl.minimum(tl.maximum(z - 2 * dd, -3.0), 3.0)\n    elif BC == 3 and DM:\n        return sp * tl.minimum(tl.maximum(z - dd, -3.0), 3.0)\n    else:\n",1),
    ("        if BC == 2 and DM:\n            key = ","        if BC < 4 and DM:\n            key = ",2),
    ("D = dm if c == 2 else 0;","D = dm if c == 2 or c == 3 and D3 else 0;",1),("'kern183 has the text","'kern210 has the text",1)):
    assert _q.count(_a)==_n,('kern183.py has changed',_q.count(_a),_a);_q=_q.replace(_a,_b)
assert _q.count('BC == 2 and DM')==2      # _near, _lev
exec(compile(_q,_put('kern210x',_q),'exec'),globals())
