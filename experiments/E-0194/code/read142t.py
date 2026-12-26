"""read142t.py (host): step 142, S8L two seeds (S8, T8) against AL two seeds (AL, QL); an item = the mean of its two seeds; items resampled. Written 12-27 06:3x before any grade of T8.
Rule: the frozen one of step 142 (plan.md), read on the two-seed mean, right by the limit (natural end). By task and seed told beside it."""
import json,sys,numpy as np
from mk139 import A,E
O=E+'results/pu_';W=A+'E-0197/out/results/pu_';J=lambda f:map(json.loads,open(f));rg=np.random.default_rng(0)
P=dict(S8=O+'d42S8',T8=O+'d42T8',AL=O+'d15AL',QL=W+'QL')
L=lambda f:{(t,u['id']):(bool(u['value']>0 and not u['hit_cap']),not u['hit_cap'],u['n_gen']) for t in('math','zebra') for u in J(f+f'_{t}.jsonl')}
V={k:L(f) for k,f in P.items()};I=sorted(V['S8']);assert len(I)==410 and all(sorted(v)==I for v in V.values())
Z={k:np.array([v[i] for i in I],float) for k,v in V.items()};T=np.array([i[0]=='math' for i in I]);ok={k:100*z[:,0] for k,z in Z.items()}
def ci(d): return '%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(d[rg.integers(0,len(d),(10000,len(d)))].mean(1),(2.5,97.5)))
s=(ok['S8']+ok['T8'])/2;a=(ok['AL']+ok['QL'])/2
for n,j in(('all',T>-1),('maths',T),('puzzles',~T)): print(n,j.sum(),'S8L %.1f AL %.1f'%(s[j].mean(),a[j].mean()),'diff',ci((s-a)[j]),'| seed 1',ci((ok['S8']-ok['AL'])[j]),'| seed 2',ci((ok['T8']-ok['QL'])[j]))
for x,y in(('S8','AL'),('T8','QL')):
    b=(Z[x][:,1]>0)&(Z[y][:,1]>0);print(x,y,'ended %.1f %.1f'%(100*Z[x][:,1].mean(),100*Z[y][:,1].mean()),'both ended',b.sum(),'right',int(Z[x][b,0].sum()),int(Z[y][b,0].sum()),'median tokens there',np.median(Z[x][b,2]),np.median(Z[y][b,2]))
