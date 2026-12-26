"""read139u.py ARM BASE (host), e.g. d39FH d15AL | d39FA d13EA: step 139 (c), natural, right by 8,192 with the answer, one seed, paired, 10,000 bootstrap draws over items"""
import sys,json,numpy as np
from mk139 import E
a,b=sys.argv[1:3];O=E+'results/pu_';TK=('math','zebra');J=lambda f:map(json.loads,open(f));rg=np.random.default_rng(0)
import os
L=lambda n:{(t,u['id']):(u['value']>0,not u['hit_cap'],u['n_gen']) for e in('','_e35') for t in TK if os.path.exists(O+f'{n}_{t}{e}.jsonl') for u in J(O+f'{n}_{t}{e}.jsonl')}
x,y=L(a),L(b);I=sorted(x);assert set(x)==set(y);X,Y=(np.array([v[k] for k in I],float) for v in(x,y));T=np.array([k[0]=='math' for k in I])
e=lambda V:(V[:,1]>0)&(V[:,2]<=8192);r=lambda V:100.*((V[:,0]>0)&e(V))
def ci(d): return '%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(d[rg.integers(0,len(d),(10000,len(d)))].mean(1),(2.5,97.5)))
def show(n,j):
    o=e(X)&e(Y)&j;print(f'{n:15s} {j.sum():4d} right {r(X)[j].mean():.1f} / {r(Y)[j].mean():.1f}: {ci((r(X)-r(Y))[j])} | ended {100*e(X)[j].mean():.1f} / {100*e(Y)[j].mean():.1f}: {ci(100.*(e(X)[j].astype(float)-e(Y)[j]))} | both ended {o.sum()}: right {int((r(X)[o]>0).sum())} / {int((r(Y)[o]>0).sum())}, mean tokens {X[o,2].mean():.0f} / {Y[o,2].mean():.0f}')
print(a,'against',b);show('all',T|~T);show('maths',T);show('puzzles',~T)
try:
    W=[{(q['meta']['task'],q['group']):q for q in J(E+f'ref130_{k}.jsonl')} for k in(1,2)];w=lambda q:len(q['gen']) if q['stopped'] and 248069 in q['gen'] else 10**6
    if all(k in W[0] for k in I):
        B=np.array([max(w(z[k]) for z in W) for k in I])
        for n,lo,hi in(('by 4,096',0,4096),('4,096-8,192',4096,8192),('8,192-16,384',8192,16384),('not in 16,384',16384,10**7)): show(n,(lo<B)&(B<=hi))
except FileNotFoundError: pass
