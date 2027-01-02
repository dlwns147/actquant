"""go443.py SCRIPT ARGS (step 443): go399.py's text (read here, not edited) with fuse443.py in place of fuse300.py: plain codec, the write rule by head"""
import os,sys
_h=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,_h);_x=open(os.path.join(_h,'go399.py')).read()
for _a,_b,_n in(('fuse300','fuse443',3),('kern300.py','kern443.py',1)): assert _x.count(_a)==_n,('go399.py has changed',_x.count(_a),_a);_x=_x.replace(_a,_b)
exec(compile(_x,os.path.join(_h,'go399.py'),'exec'),globals())
