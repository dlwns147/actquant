"""pool389.py (host): the frozen reading of step 389 (mk389.py) and 386: 8K with the NEW draws of Og (Ov) + 16K with Og, against Op, Oq, Oh. Seeds are NOT paired (p187: read179a.py asserts equal seeds, so not used): item means, items resampled. Checks here: Ov = Og's schedule, seeds + 5,000,000"""
import json,numpy as np,mk179 as K9
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179';g=np.random.default_rng(0)
for k in '01':
    a,b=(json.load(open(f'{K9.SP}/q179u50{n}{k}.json'))['rows'] for n in('Og','Ov'));assert len(a)==len(b)==200 and all(y['seed']==x['seed']+5000000 and y['prompt_ids']==x['prompt_ids'] and y['meta']['tab']==x['meta']['tab'] and y['meta']['M']==x['meta']['M'] for x,y in zip(a,b))
def L(n):
    o={};t={}
    for k,r in json.load(open(B+n+'.json'))['rows'].items(): i=k.split('#')[0];o.setdefault(i,[]).append((100*r['right'],100*(not r['stopped'])));t[i]=r['task']
    assert len(o)==200 and all(len(v)==2 for v in o.values());return {i:np.mean(v,0) for i,v in o.items()},t
D={n:L(n) for n in('u50Og','u50Ov','u50Op','u50Oq','u50Oh','v50Og','v50Op','v50Oq','v50Oh')}
for n,(o,_) in D.items(): print(n,'right %.1f not ended %.1f'%tuple(np.mean(list(o.values()),0)))
def est(P,j=0):
    X=[]
    for a,b in P:
        o,t=D[a];q=D[b][0]
        for s in('math','zebra'): X.append((np.array([o[i][j]-q[i][j] for i in o if t[i]==s])))
    w=[len(x) for x in X];f=lambda Y:np.average([y.mean() for y in Y],weights=w);b=[f([x[g.integers(len(x),size=len(x))] for x in X]) for _ in range(10000)];return '%+.2f [%.1f, %.1f]'%(f(X),*np.percentile(b,[2.5,97.5]))
for c in('Oq','Oh','Op'): print('Og -',c,'| 8K new draws',est([('u50Ov','u50'+c)]),'| 16K',est([('v50Og','v50'+c)]),'| FROZEN pooled',est([('u50Ov','u50'+c),('v50Og','v50'+c)]),'| not ended',est([('u50Ov','u50'+c),('v50Og','v50'+c)],1),'| old 8K draws',est([('u50Og','u50'+c)]))
print('Og old - new draws, 8K',est([('u50Og','u50Ov')]))
