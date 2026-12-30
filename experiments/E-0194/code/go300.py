"""go300.py SCRIPT ARGS (step 300): go207.py's text (read here, not edited) with fuse300.py: SCRIPT runs as __main__ with the fused state write by row, the deployed rule or FILL"""
import os,sys
_h=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,_h);_u=open(os.path.join(_h,'go207.py')).read();assert _u.count('fuse207')==3 and _u.count('coded writes: kern207.py')==1,'go207.py has changed'
exec(compile(_u.replace('fuse207','fuse300').replace('coded writes: kern207.py','coded writes: kern207.py / kern300.py'),os.path.join(_h,'go207.py'),'exec'),globals())
