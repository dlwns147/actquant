"""refill192.py (step 192b, arm D) = refill179w.py (text read at run time, not edited) + the driver joint192.py (GGA + PW fixed plan with the write correction, nothing added). Usage, spec, outputs as refill179w.py; packed KV store: refill179kq.py --base refill192.py"""
import os
_r=os.path.dirname(os.path.abspath(__file__));_w=os.path.join(_r,'refill179w.py');_v=open(_w).read();_a="'joint179s','joint179f','joint179p','joint179u');TABS=DRV[:2];LOSS=DRV[:4]";assert _v.count(_a)==1,'refill179w.py has changed'
exec(compile(_v.replace(_a,"'joint179s','joint179f','joint192','joint179p','joint179u');TABS=DRV[:2];LOSS=DRV[:5]"),_w,'exec'),globals())
