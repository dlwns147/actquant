"""refill300r.py (step 300) = refill179w.py (text read at run time, not edited) + the rival drivers joint300n.py / joint300h.py, at the place refill184.py gives joint184. Usage, spec, outputs as refill179w.py; packed KV store: refill179kq.py --base refill300r.py"""
import os
_r = os.path.dirname(os.path.abspath(__file__)); _w = os.path.join(_r, 'refill179w.py'); _v = open(_w).read(); _a = "'joint179s','joint179f','joint179p','joint179u');TABS=DRV[:2];LOSS=DRV[:4]"; assert _v.count(_a) == 1, 'refill179w.py has changed'
exec(compile(_v.replace(_a, "'joint179s','joint179f','joint300n','joint300h','joint179p','joint179u');TABS=DRV[:2];LOSS=DRV[:6]"), _w, 'exec'), globals())
