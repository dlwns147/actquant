"""go211.py SCRIPT ARGS (step 211): go183.py (text read here, not edited) with d211.on before the kernels of kern183.py take over. E211_ND=1 arm B (no dither at 2 bit), =0 arm X"""
import os,sys
_h=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,_h);_q=open(os.path.join(_h,'go183.py')).read()
for _a,_b in(("import state183 as Z; Z.on()","import state183 as Z,d211\n        if not said: d211.on(Z)\n        Z.on()"),("if os.environ.get('E180_FUSE') == '1': _hook()","_hook()")): assert _q.count(_a)==1,_a;_q=_q.replace(_a,_b)
exec(compile(_q,os.path.join(_h,'go183.py'),'exec'),globals())
