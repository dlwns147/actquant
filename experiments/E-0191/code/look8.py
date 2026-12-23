"""look8.py: step 8's interaction Hb - Hw - Hd + GH and the frozen comparisons, closed by the cap; prompt bootstrap 10,000"""
import json, numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/f'; Z={}
for a in ('GH','GD','GW','Hw','Hd','Hb'):
    v={}
    for k in (0,1):
        for l in open(D+f'{a}_{k}.jsonl'): r=json.loads(l); v.setdefault(r['group'],[]).append(100.*(248069 in r['gen']))
    assert len(v)==200 and all(len(x)==2 for x in v.values()); Z[a]=np.array([np.mean(v[t]) for t in sorted(v)]); print(a,Z[a].mean().round(1))
B=np.random.default_rng(0).integers(0,200,(10000,200)); ci=lambda d:[round(float(x),2) for x in (d.mean(),*np.percentile(d[B].mean(1),(2.5,97.5)))]
for n,d in (('HELP GH-Hw',Z['GH']-Z['Hw']),('GH-GW',Z['GH']-Z['GW']),('Hw-GW',Z['Hw']-Z['GW']),('HARM GH-Hd',Z['GH']-Z['Hd']),('GH-GD',Z['GH']-Z['GD']),('Hd-GD',Z['Hd']-Z['GD']),('both GH-Hb',Z['GH']-Z['Hb']),('interaction',Z['Hb']-Z['Hw']-Z['Hd']+Z['GH'])): print(n,ci(d))
