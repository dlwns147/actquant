"""surv194l.py: the 160 long forced texts: chance that a sampler closes somewhere (S = 1 - prod(1 - p), last position left out) under exact, L22, S77; the 32 texts of 6c (largest exact hazard) against the other 128"""
import json,numpy as np
from multiprocessing import Pool
D='/SSD/actquant_rloop/E-0191/'
def load(n):
    S={x['rid']:x['meta'] for x in json.load(open(D+'specs/p_long.json'))['rows']};o={}
    for l in open(D+f'out/f/p_long_{n}.jsonl'): r=json.loads(l);m=S[r['rid']];p=np.exp(np.array([a[1] for a in r['st']],float)[:(m['think'] or len(r['gen']))-1]);o[r['rid']]=(p.sum(),1-np.exp(np.log1p(-np.clip(p,0,.999999)).sum()))
    return o
if __name__=='__main__':
    N=['ZERO','L22','S77'];Z=dict(zip(N,Pool(3).map(load,N)));q={x['meta']['src'] for c in range(4) for x in json.load(open(D+f'specs/q_{c}.json'))['rows']};X=sorted(Z['ZERO']);s=np.array([x in q for x in X]);M={n:np.array([Z[n][x] for x in X]) for n in N};print('texts',len(X),'selected',s.sum())
    for t,i in(('all 160',s|True),('the 32 of 6c',s),('the other 128',~s)):
        j=np.random.default_rng(0).integers(0,i.sum(),(4000,i.sum()));print(t,'exact H %.3f S %.1f %%'%(M['ZERO'][i,0].mean(),100*M['ZERO'][i,1].mean()),*[f"| {n} H {M[n][i,0].mean():.3f} dS {100*(M[n]-M['ZERO'])[i,1].mean():+.1f} [%.1f, %.1f]"%tuple(np.percentile(100*(M[n]-M['ZERO'])[i,1][j].mean(1),[2.5,97.5])) for n in N[1:]])
