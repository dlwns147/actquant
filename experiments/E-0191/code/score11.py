"""score11.py: step 11 (plan.md), written before any output was read. All ten plan pairs: deployed gap, law gap, mismatch; closed by the cap; prompt bootstrap 10,000. Stops unless every arm has both seeds"""
import json, numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; Z={}
F=dict(EE='E-0190/out/d/EE',HX1017='E-0190/out/d/RSR',HG7='E-0190/out/d/HG7',DB7='E-0190/out/d/DBR',W5E='E-0190/out/d/W5E',W5S='E-0190/out/d/W5S',LH='E-0191/out/f/fLH',LG='E-0191/out/f/fLG',LD='E-0191/out/f/fLD',LE='E-0191/out/f/fLE',LW='E-0191/out/f/fLW')
for a,f in F.items():
    v={}
    for k in (0,1):
        R=[json.loads(l) for l in open(D+f'{f}_{k}.jsonl')]; assert len(R)==200,(a,k,len(R))
        for r in R: g=r['gen']; v.setdefault(r['group'],[]).append((100.*(248069 in g),g.index(248069) if 248069 in g else len(g)))
    assert len(v)==200 and all(len(x)==2 for x in v.values()); Z[a]=np.array([np.mean(v[t],0) for t in sorted(v)]); print(a,'closed %.1f tokens %.0f'%tuple(Z[a].mean(0)))
B=np.random.default_rng(0).integers(0,200,(10000,200)); ci=lambda d:[round(float(x),2) for x in (d.mean(),*np.percentile(d[B].mean(1),(2.5,97.5)))]; C={a:Z[a][:,0] for a in Z}; P=[('HX1017','LH'),('HG7','LG'),('DB7','LD'),('W5E','LE'),('W5S','LW')]; o={}
for d,l in P: o[f'{d} deployed - law']=ci(C[d]-C[l]); o[f'{l} - exact']=ci(C[l]-C['EE'])
ok=True
for i in range(5):
    for j in range(i+1,5):
        (d,l),(e,m)=P[i],P[j]; mm=ci(C[d]-C[e]-C[l]+C[m]); o[f'{d} - {e}']=dict(deployed=ci(C[d]-C[e]),law=ci(C[l]-C[m]),mismatch=mm); ok&=abs(mm[0])<=5 and (('W5E' not in (d,e)) or mm[1]<=0<=mm[2])
ew=ci(C['LE']-C['LW']); hd=ci(C['LH']-C['LD']); o['LE - LW']=ew; o['LH - LD']=hd
o['MEDIATOR HOLDS']=bool(ok); o['FORM WAS THE FAULT']=bool(ew[0]<=4 and ew[1]<=0<=ew[2]); o['KILLED']=bool(hd[0]<6.75 or (ew[0]>=4 and ew[1]>0))
for k,v in o.items(): print(k,v)
json.dump(o,open('experiments/E-0191/results/step11.json','w'),indent=1)
