"""refill276c.py (step 276c) = refill276.py (text read at run time, not edited) with state276c.py. Usage, spec, outputs as there; MEM276=1: account of the memory by owner (mem276.py)"""
import os
_pc=os.path.dirname(os.path.abspath(__file__));_fc=os.path.join(_pc,'refill276.py');_tc=open(_fc).read()
for _x1,_y1 in(("'state276.py','kern276.py')","'state276.py','kern276.py','state276c.py')"),('import state276;return state276.adapt(','import state276c;return state276c.adapt(')): assert _tc.count(_x1)==1,('refill276.py has changed',_x1);_tc=_tc.replace(_x1,_y1)
exec(compile(_tc,_fc,'exec'),globals())
