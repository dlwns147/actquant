"""read331.py (host): step 331, rules frozen in mk331.py, written before any output"""
import json,numpy as np,sol322c as S
pl=json.load(open('../plan328_h1r7_a50.json'));ids=list(pl);W=np.random.default_rng(0).multinomial(8,[1/8]*8,20000);V=[]
for i,t in enumerate(ids):
    q={}
    for f in('rq328','rq331'): z=np.load(S.D+f'E-0194/b/{f}_h1r7_a50_{i}.jsonl.kl.npz');q.update({n:v.astype(float) for n,v in zip(json.loads(str(z['names'][0])),z['kl'][0]) if n!='exact' or f=='rq328'})
    V.append(q)
def r(a,b): m=[min(pl[t]['reach']['SP'],pl[t]['reach']['G2']) for t in ids];x,y=(np.array([v[k][:n].sum() for v,n in zip(V,m)]) for k in(a,b));h=(W@x)/(W@y);return '%.3f [%.3f, %.3f], lower in %d of 8 | %s'%(x.sum()/y.sum(),*np.percentile(h,[2.5,97.5]),(x<y).sum(),(x/y).round(2).tolist()),x.sum()/y.sum(),np.percentile(h,97.5)
for a,b,n in(('SP','C','heads, on SP\'s mix'),('S','G2','heads, on GGA\'s mix'),('SP','S','mix, SP\'s heads'),('C','G2','mix, GGA\'s heads'),('SP','G2','both')): print(f'{a} / {b} ({n})',r(a,b)[0])
_,m,u=r('SP','C');print('FROZEN:','THE HEAD CHOICE ITSELF' if m<=.9 and u<1 else 'smaller than .10, told so' if u<1 else 'WIDTH MIX, not the choice of heads')
