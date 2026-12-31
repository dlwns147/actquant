import json,numpy as np
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179';g=np.random.default_rng(0)
L=lambda n:json.load(open(P+n+'.json'))['rows']
D={}
for c in('r50','u50','r60','u60'):
    x,o=L(c+'X'),L(c+'Op');assert set(x)==set(o)
    for k in x:
        i=k.split('#')[0];D.setdefault(c,{}).setdefault((x[k]['task'],i),[]).append(100*(x[k]['right']-o[k]['right']))
items={};
for c in D:
    for k,v in D[c].items(): items.setdefault((c[0],)+k,{})[c]=np.mean(v)
def est(T,only=None):
    keys=[k for k in items if only is None or only in k[1]];by={};[by.setdefault((k[0],k[1]),[]).append(k) for k in keys]
    f=lambda S:np.mean([np.mean([items[k][c] for k in S if k[0]==c[0]]) for c in D]);p=f(keys)
    b=[f([v[j] for v in by.values() for j in g.integers(len(v),size=len(v))]) for _ in range(3000)];return round(p,2),np.round(np.percentile(b,[2.5,97.5]),2)
print({c:round(np.mean([v for v in map(np.mean,D[c].values())]),2) for c in D},{k[1] for k in items})
print('all',est(1),'maths',est(1,'math'),'puzzles',est(1,'zebra'))
