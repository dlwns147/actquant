"""refill199.py (step 199) = refill179w.py (text read at run time, not edited) + the driver joint199.py (arm O: arm X without the write correction). Usage, spec, outputs as refill179w.py; packed KV store: refill179kq.py --base refill199.py"""
import os
_r=os.path.dirname(os.path.abspath(__file__));_w=os.path.join(_r,'refill179w.py');_v=open(_w).read()
for _c,_d in(("\"DRV=('joint179','joint179w','joint179s','joint179f','joint179p','joint179u');TABS=DRV[:2];LOSS=DRV[:4]\"","\"DRV=('joint179','joint199','joint179w','joint179s','joint179f','joint179p','joint179u');TABS=DRV[:3];LOSS=DRV[:5]\""),('"if d in DRV[2:]: R+="','"if d in DRV[3:]: R+="')): assert _v.count(_c)==1,('refill179w.py has changed',_c);_v=_v.replace(_c,_d)
exec(compile(_v,_w,'exec'),globals())
