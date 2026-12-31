"""pool384.py (host): Op - Og over every main-table cell on file, POST HOC (4K was read after the verdict of 383): item means of two seeds, items resampled inside length x task; a text class counts once per cap"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179';g=np.random.default_rng(0)
def L(n):
    o={};t={}
    for k,r in json.load(open(B+n+'.json'))['rows'].items(): i=k.split('#')[0];o.setdefault(i,[]).append(100*r['right']);t[i]=r['task']
    assert len(o)==200 and all(len(v)==2 for v in o.values());return {i:np.mean(v) for i,v in o.items()},t
C={c:(lambda a,b:{s:np.array([a[0][i]-b[0][i] for i in sorted(a[0]) if a[1][i]==s]) for s in('math','zebra')})(L(c+'Op'),L(c+'Og')) for c in('r50','u50','v50','r60')}
def est(cs):
    # the same items stand in r50 and r60: drawn together
    d=[];cl={}
    for c in cs: cl.setdefault(c[0],[]).append(c)
    X=[(np.stack([C[c][s] for c in v])) for v in cl.values() for s in('math','zebra')]
    tot=sum(x.size for x in X);f=lambda Y:sum(y.sum() for y in Y)/tot
    b=[f([x[:,g.integers(x.shape[1],size=x.shape[1])] for x in X]) for _ in range(10000)];return '%+.2f [%.1f, %.1f]'%(f(X),*np.percentile(b,[2.5,97.5]))
for cs in(['r50'],['u50'],['v50'],['r60'],['u50','v50'],['r50','u50','v50'],['r50','u50','v50','r60']): print('Op - Og',cs,est(cs))
