"""look5b.py: step 5b beside its verdict: is the plan gap of the deployed arms equal to the gap of the gain-only arms, pair by pair? closed by the cap, prompt bootstrap 10,000"""
import json, numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; Z={}
for a,f in (('EE','E-0190/out/d/EE'),('RSR','E-0190/out/d/RSR'),('DBR','E-0190/out/d/DBR'),('W5S','E-0190/out/d/W5S'),('HG7','E-0190/out/d/HG7'),('W5E','E-0190/out/d/W5E'),('GH','E-0191/out/f/fGH'),('GD','E-0191/out/f/fGD'),('GW','E-0191/out/f/fGW'),('GG','E-0191/out/f/fGG'),('GE','E-0191/out/f/fGE')):
    v={}
    for k in (0,1):
        for r in map(json.loads,open(D+f'{f}_{k}.jsonl')): v.setdefault(r['group'],[]).append(100.*(248069 in r['gen']))
    assert len(v)==200 and all(len(x)==2 for x in v.values()); Z[a]=np.array([np.mean(v[t]) for t in sorted(v)])
B=np.random.default_rng(0).integers(0,200,(10000,200)); ci=lambda d:[round(float(x),2) for x in (d.mean(),*np.percentile(d[B].mean(1),(2.5,97.5)))]
P=[('RSR','GH'),('HG7','GG'),('DBR','GD'),('W5E','GE'),('W5S','GW')]
for d,g in P: print(d,'deployed - gain-only',ci(Z[d]-Z[g]))
for i in range(5):
    for j in range(i+1,5): (d,g),(d2,g2)=P[i],P[j]; print(d,'-',d2,'deployed',ci(Z[d]-Z[d2]),'gain-only',ci(Z[g]-Z[g2]),'mismatch',ci(Z[d]-Z[d2]-Z[g]+Z[g2]))
