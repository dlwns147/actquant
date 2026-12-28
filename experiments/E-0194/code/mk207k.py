"""mk207k.py forced v | agree v (step 207) = mk179k.py (read at run time, not edited) for the smoke names s207v / s207kv"""
import os
_f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'mk179k.py');_s=open(_f).read()
for _a,_b,_n in(("s179k{a}","s207k{a}",5),("s179{a}","s207{a}",3)): assert _s.count(_a)==_n,('mk179k.py has changed',_a,_s.count(_a));_s=_s.replace(_a,_b)
exec(compile(_s,_f,'exec'),globals())
