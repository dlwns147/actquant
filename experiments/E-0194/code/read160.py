"""read160.py (host): step 160, PM-KVQ as published (our port, no learned K scaling) on N16, right by 24,576 (score24.py), paired with K and JK by item and seed, items resampled (10,000). Written 12-27 19:0x before any score of P"""
import json,collections,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/pu24_'
def load(n):
    r={}
    for t in('math','zebra'):
        for x in map(json.loads,open(f'{D}{n}_{t}.jsonl')): assert x['id'] not in r; r[x['id']]=x
    return r
A={k:load(n) for k,n in dict(P='d40cP',K='d40cK',JK='d44cJK').items()};I=sorted(A['P']);assert len(I)==400 and all(set(A[k])==set(I) for k in A),{k:len(v) for k,v in A.items()}
g=collections.defaultdict(list)
for i in I: g[i.split('#')[0]].append(i)
G=sorted(g);assert all(len(v)==2 for v in g.values());rng=np.random.default_rng(160);W=rng.integers(0,len(G),(10000,len(G)))
v=lambda k,f:np.array([np.mean([f(A[k][i]) for i in g[x]]) for x in G])*100
def ci(d): m=d[W].mean(1);return f'{d.mean():+.1f} [{np.percentile(m,2.5):.1f}, {np.percentile(m,97.5):.1f}]'
ok=lambda r:float(r['value']);end=lambda r:float(not r['hit_cap'])
for k in A: print(k,'right %.1f'%v(k,ok).mean(),'ended %.1f'%v(k,end).mean(),'tokens %.0f'%np.mean([r['n_gen'] for r in A[k].values()]),{t:'%.1f (%d)'%(100*np.mean([ok(r) for r in A[k].values() if r['task']==t]),sum(r['task']==t for r in A[k].values())) for t in('math','zebra')})
for a,b in(('P','K'),('P','JK')): print(a,'-',b,'right',ci(v(a,ok)-v(b,ok)),'ended',ci(v(a,end)-v(b,end)))
