"""score114b.py (host): partner p55's second point, written before any t114 output: I7 - HXu (positive = I7 worse) of score114.py's measures by the enforced outcome of KI and KB on the same items"""
import sys,os,json;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from score114 import *
g=lambda f:json.load(open(A+'E-0194/b/results/'+f))['forced'];FI,FB=g('d109x_forced.json')['KI'],g('d107_forced.json')['KB']
def al(n): return {(t,u['id']):(u['value']>0 and u['n_gen']<=8192 and not u['hit_cap']) for e in('','_e35') for t in('math','zebra') for f in[A+f'E-0194/b/results/pu_{n}_{t}{e}.jsonl'] if os.path.exists(f) for u in map(json.loads,open(f))}
nI,nB=al('d9KI'),al('d7KB');ok=lambda F,N,k:(F[k[0]+'|'+k[1]]>0) if k[0]+'|'+k[1] in F else N[k]
K=[(SP[k]['meta']['task'],SP[k]['group']) for k in I];G=np.array([('KB wins' if ok(FB,nB,k) and not ok(FI,nI,k) else 'KI wins' if ok(FI,nI,k) and not ok(FB,nB,k) else 'same') for k in K]);d=D['I7']-D['HXu']
for w in('KB wins','KI wins','same'): j=G==w;print(w,j.sum(),' | '.join(f'{q} {d[j&(zb if q in("struct","values","slip") else True)][:,i].mean():+.3f}' for i,q in enumerate(Q)))
