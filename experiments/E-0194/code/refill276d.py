"""refill276d.py (step 276d) = refill276.py (text read at run time, not edited) with state276d.py (the repaired state276c.py). Usage, spec, outputs as there; MEM276=1: account of the memory by owner (mem276d.py)"""
import os
_pc=os.path.dirname(os.path.abspath(__file__));_fc=os.path.join(_pc,'refill276.py');_tc=open(_fc).read()
for _x1,_y1 in(("'state276.py','kern276.py')","'state276.py','kern276.py','state276c.py','state276d.py')"),('import state276;return state276.adapt(','import state276d;return state276d.adapt(')): assert _tc.count(_x1)==1,('refill276.py has changed',_x1);_tc=_tc.replace(_x1,_y1)
exec(compile(_tc,_fc,'exec'),globals())
