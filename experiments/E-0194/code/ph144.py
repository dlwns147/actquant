"""ph144.py (host), POST HOC beside the frozen reading of step 144 N4: JS, JK against PM-KVQ, static, 3 > 2, and against H and K together; by seed; after the conversion"""
import json,numpy as np
import mk144 as X
E=X.E+'results/pu_';J=lambda f:map(json.loads,open(f));rg=np.random.default_rng(0)
def L(n): return {y['id']:(float(y['value']>0 and not y['hit_cap']),y['n_gen'],t) for t in('math','zebra') for y in J(E+f'{n}_{t}.jsonl')}
V={n:L(f) for n,f in dict(K='d40aK',H='d40aH' if __import__('os').path.exists(E+'d40aH_math.jsonl') else 'd40cH',P='d40aP',O='d40aO',S='d40aS',JS='d44aJS',JK='d44aJK').items()}
I=sorted({k.split('#')[0] for k in V['K']});m={n:np.array([[100*v[f'{i}#{s}'][0] if f'{i}#{s}' in v else np.nan for s in SD] for i in I]) for SD in [sorted({k.split('#')[1] for k in V['K']})] for n,v in V.items()}
def ci(d): return '%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(d[rg.integers(0,len(d),(10000,len(d)))].mean(1),(2.5,97.5)))
print({n:round(float(np.nanmean(x)),1) for n,x in m.items()})
for a in('JS','JK'):
    for b in('K','H','P','O','S'): print(a,'-',b,ci((m[a]-m[b]).mean(1)),'by seed',[ci((m[a]-m[b])[:,s]) for s in(0,1)])
    print(a,'- (H+K)/2',ci((m[a]-(m['H']+m['K'])/2).mean(1)))
