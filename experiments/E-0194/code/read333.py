"""read333.py (host): step 333, rules frozen in mk333.py"""
import json,numpy as np,sol322c as S
a_=json.load(open('../plan328_h1r7_a50.json'));b_=json.load(open('../plan333_h1r7_a50.json'));ids=list(a_);W=np.random.default_rng(0).multinomial(8,[1/8]*8,20000);V=[]
for i,t in enumerate(ids):
    q={}
    for f in('rq328','rq333'): z=np.load(S.D+f'E-0194/b/{f}_h1r7_a50_{i}.jsonl.kl.npz');q.update({n:v.astype(float) for n,v in zip(json.loads(str(z['names'][0])),z['kl'][0]) if n!='exact' or f=='rq328'})
    V.append((q,{**a_[t]['reach'],**b_[t]['reach']}))
def r(a,b):
    x,y=(np.array([q[k][:min(R[a],R[b],R['SP'])].sum() for q,R in V]) for k in(a,b));h=(W@x)/(W@y);return x.sum()/y.sum(),*np.percentile(h,[2.5,97.5]),(x<y).sum(),(x/y).round(2).tolist()
B=None
for a,b in(('M2','SP'),('MJ','SP'),('M2','G2'),('MJ','G2'),('SP','G2')):
    v=r(a,b);print(f'{a} / {b} %.3f [%.3f, %.3f], lower in %d of 8 | %s'%v,ids if a+b=='M2SP' else '')
    if b=='SP' and (B is None or v[0]<B[0]): B=v
print('FROZEN:','AT THE CEILING of single-head prices' if B[0]>=.95 else 'ROOM LEFT: name the heads' if B[0]<.9 and B[2]<1 else 'OPEN')
