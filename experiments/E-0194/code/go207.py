"""go207.py SCRIPT ARGS (step 207): go183.py (text read here, not edited) with fuse207.py / kern207.py: SCRIPT runs as __main__ with the fused state write that knows a queue length a head. There is no arm V on other kernels: always on. Log line '[k183] launched by python: {'fused': ..' as there"""
import os,sys
_h=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,_h);_q=open(os.path.join(_h,'go183.py')).read()
for _a,_b in(("import state183 as Z; Z.on()","import fuse207 as Z; Z.on()"),("sys.modules.get('state183')","sys.modules.get('fuse207')"),("if os.environ.get('E180_FUSE') == '1': _hook()","_hook()"),("coded writes: kern183.py","coded writes: kern207.py")): assert _q.count(_a)==1,_a;_q=_q.replace(_a,_b)
exec(compile(_q,os.path.join(_h,'go183.py'),'exec'),globals())
