"""refill179.py (step 179) = refill162c.py (text read at run time, not edited) for the drivers with the window of win179.py, and a row ends when its memory is full (win179.full).
usage, spec, outputs as refill162c.py: refill179.py --driver joint179|joint179s|joint179p|joint179u --spec S --out O. OUT.info.json refill.full = cached tokens at which a row's memory was full, 0 = never"""
import os
_h=os.path.dirname(os.path.abspath(__file__));_f=os.path.join(_h,'refill162c.py');_q=open(_f).read()
for _a,_b in(("DRV=('joint159','joint161','joint159m','joint164','joint164m','joint144','joint138');TABS=DRV[:5];LOSS=('joint161','joint164','joint164m')","DRV=('joint179','joint179s','joint179p','joint179u');TABS=DRV[:1];LOSS=DRV[:2]"),("    if d in TABS: import importlib;s,F=","    if d in DRV: import importlib;s,F="),
    ("if d=='joint138': R+=","if d in DRV[1:]: R+="),("for m in('joint164','joint164m')[:1+(d=='joint164m')] if d in('joint164','joint164m'))","for m in('joint164','win179'))"),
    ("not BR.forced_at(it,len(it['_gen'])-1)): fin(r)","not BR.forced_at(it,len(it['_gen'])-1)) or RF.g['W9'].full(sl,r): fin(r)"),
    ("refill=dict(driver=RF.driver,","refill=dict(driver=RF.driver,full=[getattr(RF.H[i]['led'],'fullat',0) for i in range(len(rows))],"),
    ("+os.environ.get('RF_STORE','')+","+os.environ.get('RF_STORE','')+'KVSIGN'+str(__import__('win179').kvsign(RF.spec))+"),("    X=spec['rows'];RF.rows=X;","    RF.spec={k:v for k,v in spec.items() if k!='rows'};X=spec['rows'];RF.rows=X;")): assert _q.count(_a)==1,(_q.count(_a),_a);_q=_q.replace(_a,_b)
exec(compile(_q,_f,'exec'),globals())
