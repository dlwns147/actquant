"""go210.py SCRIPT ARGS (step 210): go183.py (text read here, not edited) with d210.on: the fused state write is kern210.py's. E210_D3=1 arm T (dither at 3 bit), =0 arm X. No other kernels: always on"""
import os,sys
_h=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,_h);_q=open(os.path.join(_h,'go183.py')).read()
for _a,_b in(("import state183 as Z; Z.on()","import state183 as Z,d210; d210.on(Z); Z.on()"),("if os.environ.get('E180_FUSE') == '1': _hook()","_hook()"),("coded writes: kern183.py","coded writes: kern210.py")): assert _q.count(_a)==1,_a;_q=_q.replace(_a,_b)
exec(compile(_q,os.path.join(_h,'go183.py'),'exec'),globals())
