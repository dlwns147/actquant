"""go285.py SCRIPT ARGS (step 285): go207.py's text (read here, not edited) with fuse285.py / kern285.py: SCRIPT runs as __main__ with the fused state write that knows the kept key rows of a head"""
import os,sys
_h=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,_h);_u=open(os.path.join(_h,'go207.py')).read();assert _u.count('fuse207')==3 and _u.count('kern207')==2,'go207.py has changed'
exec(compile(_u.replace('fuse207','fuse285').replace('kern207','kern285'),os.path.join(_h,'go207.py'),'exec'),globals())
