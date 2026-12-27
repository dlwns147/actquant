"""refill179w.py (step 179) = refill179.py (text read at run time, not edited) + the drivers joint179w.py (state path 8 > 6 > 4 > 3 > 2) and joint179f.py (GGA + PW plans that fill a cap). usage, spec, outputs as refill179.py: refill179w.py --driver joint179w|joint179|.. --spec S --out O
Kept rows (RF_SAVE): the new files, the menu and the constants' names are part of the key"""
import os
_h=os.path.dirname(os.path.abspath(__file__));_g=os.path.join(_h,'refill179.py');_t=open(_g).read()
for _a,_b in(("DRV=('joint179','joint179s','joint179p','joint179u');TABS=DRV[:1];LOSS=DRV[:2]","DRV=('joint179','joint179w','joint179s','joint179f','joint179p','joint179u');TABS=DRV[:2];LOSS=DRV[:4]"),("if d in DRV[1:]: R+=","if d in DRV[2:]: R+="),("for m in('joint164','win179'))","for m in('joint164','win179','joint164m','joint179w','state159b','state179'))"),
    ("+'KVSIGN'+","+str([RF.spec.get(q) for q in('mid','cells','drop')])+'KVSIGN'+")): assert _t.count(_a)==1,(_t.count(_a),_a);_t=_t.replace(_a,_b)
exec(compile(_t,_g,'exec'),globals())
