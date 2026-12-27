"""refill166.py = refill162b.py (text read at run time, not edited) that also knows the driver joint166.py. Usage, spec and outputs as refill162b.py: refill166.py --driver joint166 --spec S --out O"""
import os
_h=os.path.dirname(os.path.abspath(__file__));_f=os.path.join(_h,'refill162b.py');_q=open(_f).read()
for _a,_b in(("'joint144','joint138');TABS","'joint144','joint138','joint166');TABS"),("if d in TABS: import importlib;","if d in TABS or d=='joint166': import importlib;"),("if d=='joint161' else (\"BN.install","if d in('joint161','joint166') else (\"BN.install"),("if d=='joint138': R+=","if d in('joint138','joint166'): R+=")): assert _q.count(_a)==1,(_q.count(_a),_a);_q=_q.replace(_a,_b)
exec(compile(_q,_f,'exec'),globals())
