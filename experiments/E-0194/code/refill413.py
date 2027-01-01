"""refill413.py (step 413) = refill276.py (text read at run time, not edited) with state413.py in place of state276.py. Usage, spec, outputs as there: refill413.py --base refill371o.py (joint371) | refill346.py (joint214) --driver .. --spec S --out O; through k413.sh"""
import os
_p413=os.path.dirname(os.path.abspath(__file__));_f413=os.path.join(_p413,'refill276.py');_t413=open(_f413).read()
for _x1,_y1 in(("'state276.py','kern276.py')","'state276.py','kern276.py','state276c.py','state276d.py','state413.py')"),('import state276;return state276.adapt(','import state413;return state413.adapt(')): assert _t413.count(_x1)==1,('refill276.py has changed',_x1);_t413=_t413.replace(_x1,_y1)
exec(compile(_t413,_f413,'exec'),globals())
