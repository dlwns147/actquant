"""read142.py (host): step 142, S8L against AL seed 1 and FH: right answers by a number of CACHED tokens (prompt + written), beside read139u.py"""
import json,numpy as np
from mk139 import E
O=E+'results/pu_';J=lambda f:map(json.loads,open(f));rg=np.random.default_rng(0);L=lambda n:{(t,u['id']):(u['value']>0 and not u['hit_cap'],u['n_gen']) for t in('math','zebra') for u in J(O+f'{n}_{t}.jsonl')};P={}
for k in range(7):
    for x in json.load(open(E[:-len('E-0194/b/')]+f'E-0191/specs/bd42S8_{k:02d}.json'))['rows']: P[x['group']]=len(x['prompt_ids'])
v={n:L(n) for n in('d42S8','d15AL','d39FH')};I=sorted(v['d42S8'])
for c in(4096,5760,6912,10**6):
    R={n:np.array([z[k][0] and P[k[1]]+z[k][1]<=c for k in I],float)*100 for n,z in v.items()};d=lambda a,b:(lambda q:'%+.1f [%.1f, %.1f]'%(q.mean(),*np.percentile(q[rg.integers(0,len(q),(10000,len(q)))].mean(1),(2.5,97.5))))(R[a]-R[b]);print('right by',c,'cached tokens:',{n:round(float(x.mean()),1) for n,x in R.items()},'S8L - AL',d('d42S8','d15AL'),'| S8L - FH',d('d42S8','d39FH'))
