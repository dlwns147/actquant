"""refill193.py (step 193) = refill179w.py (text read at run time, not edited) + the drivers joint193e.py (arm E = arm C + kappa 2) and joint193w.py (arm W = arm Y + kappa 2). Usage, spec, outputs as refill179w.py; packed KV store: refill179kq.py --base refill193.py. kappa is part of the key of kept rows"""
import os
_r=os.path.dirname(os.path.abspath(__file__));_w=os.path.join(_r,'refill179w.py');_v=open(_w).read()
for _c,_d in(("\"DRV=('joint179','joint179w','joint179s','joint179f','joint179p','joint179u');TABS=DRV[:2];LOSS=DRV[:4]\"","\"DRV=('joint179','joint193w','joint179w','joint179s','joint179f','joint193e','joint179p','joint179u');TABS=DRV[:3];LOSS=DRV[:6]\""),('"if d in DRV[2:]: R+="','"if d in DRV[3:]: R+="'),("('mid','cells','drop')])+'KVSIGN'+","('mid','cells','drop','kappa')])+'KVSIGN'+")): assert _v.count(_c)==1,('refill179w.py has changed',_c);_v=_v.replace(_c,_d)
exec(compile(_v,_w,'exec'),globals())
