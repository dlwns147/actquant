"""fuse285.py (step 285): fuse207.py's text (read here, not edited) launching kern285.py: every launch of a layer also gets the head's row order X.rk[j] and the rows it keeps X.kr[j] of state285.py. Switched on by go285.py"""
import os as _o285
_h285=_o285.path.join(_o285.path.dirname(_o285.path.abspath(__file__)),'fuse207.py');_s285=open(_h285).read()
for _x,_y,_z in(("kern207 as Q","kern285 as Q",1),("loss=None, kq=None):","loss=None, kq=None, rk=None, kr=None):",1),("last(ly), kq, only, loss): N","last(ly), kq, rk, kr, only, loss): N",1),("S8.X.kq[j])","S8.X.kq[j], S8.X.rk[j], S8.X.kr[j])",2),("sys.modules.get('state207')","sys.modules.get('state285')",1),("'fuse207(state183.py)'","'fuse285(state183.py)'",1)):
    assert _s285.count(_x)==_z,('fuse207.py has changed',_s285.count(_x),_x);_s285=_s285.replace(_x,_y)
exec(compile(_s285,_h285,'exec'),globals())
