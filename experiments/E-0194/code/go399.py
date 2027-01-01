"""go399.py SCRIPT ARGS (step 399 d): go300.py's program (go207.py's text with fuse300.py) with d399.on before the kernels take over"""
import os,sys
_h=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,_h);_u=open(os.path.join(_h,'go207.py')).read();assert _u.count('fuse207')==3 and _u.count('import fuse207 as Z; Z.on()')==1 and _u.count('coded writes: kern207.py')==1,'go207.py has changed'
exec(compile(_u.replace('import fuse207 as Z; Z.on()','import fuse300 as Z,d399; d399.on(Z); Z.on()').replace('fuse207','fuse300').replace('coded writes: kern207.py','coded writes: kern207.py / kern300.py'),os.path.join(_h,'go207.py'),'exec'),globals())
