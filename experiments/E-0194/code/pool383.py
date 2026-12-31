"""pool383.py (host): step 383's frozen reading: Op - Og pooled over 8K and 16K .50, items resampled with both seeds, cells and tasks as strata; and by length reached"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179';g=np.random.default_rng(0);L=lambda n:json.load(open(B+n+'.json'))['rows']
I={};E={}
for c in('u50','v50'):
    p,q=L(c+'Op'),L(c+'Og');assert set(p)==set(q)and len(p)==400
    for k in p: I.setdefault((c,p[k]['task']),{}).setdefault(k.split('#')[0],[]).append((100*(p[k]['right']-q[k]['right']),-100*(p[k]['stopped']-q[k]['stopped'])))
    m=max(r['n'] for r in q.values())
    for f in(.5,.6,.7,.8,.85,.9,.95,1): print(c,'ended by',int(f*m),*(t+' Op %.1f Og %.1f'%tuple(100*np.mean([r['stopped'] and r['n']<=f*m for r in s.values() if r['task']==t]) for s in(p,q)) for t in('math','zebra')))
def est(S,j):
    X=[np.array([np.mean([v[j] for v in x]) for x in I[s].values()]) for s in S];w=[len(x) for x in X];f=lambda Y:np.average([y.mean() for y in Y],weights=w)
    b=[f([x[g.integers(len(x),size=len(x))] for x in X]) for _ in range(10000)];return '%+.2f [%.1f, %.1f]'%(f(X),*np.percentile(b,[2.5,97.5]))
for n,S in(('POOLED',list(I)),('8K',[s for s in I if s[0]=='u50']),('16K',[s for s in I if s[0]=='v50']),('maths',[s for s in I if s[1]=='math']),('puzzles',[s for s in I if s[1]!='math'])): print(n,'items',sum(len(I[s]) for s in S),'right Op - Og',est(S,0),'not ended',est(S,1))
