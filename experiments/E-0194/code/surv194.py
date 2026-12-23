"""surv194.py: why the summed close probability misled for (17,28). Per head set of 6c, from the saved per-token log p(close): summed hazard H, probability that a sampler closes somewhere S = 1 - prod(1 - p) (whole text, and without the last position), split by exact's own H (texts that would close anyway or not), and the same with p < 0.05 set to 0 (nucleus 0.95 removes a rare token)"""
import json,numpy as np
from multiprocessing import Pool
D='/SSD/actquant_rloop/E-0191/'
def load(c):
    S={x['rid']:x['meta'] for x in json.load(open(D+f'specs/q_{c}.json'))['rows']};o=[]
    for l in open(D+f'out/f/q_{c}.jsonl'): r=json.loads(l);m=S[r['rid']];p=np.exp(np.array([a[1] for a in r['st']],float)[:(m['think'] or len(r['gen']))-1]);f=lambda p:[p.sum(),1-np.exp(np.log1p(-np.clip(p,0,.999999)).sum())];o.append((m['src'],m['set'],f(p)+f(p*(p>=.05))+[p.max(),(p>=.05).sum(),p[p<.05].sum()]))
    return o
with Pool(4) as q: A=sum(q.map(load,range(4)),[])
U=list(dict.fromkeys(a[1] for a in A));X=sorted({a[0] for a in A});V={(a[0],a[1]):a[2] for a in A};M={u:np.array([V[x,u] for x in X]) for u in U};e=M['none'];o=np.argsort(e[:,0]);j=np.random.default_rng(0).integers(0,len(X),(4000,len(X)))
print('texts',len(X),'exact H per text',np.sort(e[:,0]).round(2).tolist());print('set: change of S (points) [bootstrap] | S after nucleus cut | by third of exact H: dS nucleus low, mid, high | sum of H by third | dH from p >= 0.05, below')
for u in sorted(U,key=lambda u:-M[u][:,1].mean()):
    if u=='none': continue
    d=100*(M[u]-e);b=np.percentile(d[j][:,:,1].mean(1),[2.5,97.5]);b3=np.percentile(d[j][:,:,3].mean(1),[2.5,97.5]);t=np.array_split(o,3);print(f'{u:6} {d[:,1].mean():+.1f} [{b[0]:+.1f}, {b[1]:+.1f}] | {d[:,3].mean():+.1f} [{b3[0]:+.1f}, {b3[1]:+.1f}] |',' '.join(f'{d[i,3].mean():+.1f}' for i in t),'|',' '.join(f'{(M[u]-e)[i,0].sum():+.2f}' for i in t),'|',f'{(M[u]-e)[:,2].sum():+.2f} {(M[u]-e)[:,6].sum():+.2f}')
print('exact S mean',e[:,1].mean().round(3),'nucleus',e[:,3].mean().round(3))
