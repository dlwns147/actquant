"""read363q.py (host): step 363 (c), rules frozen in mk363q.py; written before any output"""
import json,numpy as np,sol322c as S
pl=json.load(open('../plan363q_h1r7_a50.json'));ids=list(pl);W=np.random.default_rng(0).multinomial(8,[1/8]*8,20000);V=[]
for i,t in enumerate(ids):
    q={}
    for z_ in 'ab': z=np.load(S.D+f'E-0194/b/rq363q_h1r7_{z_}{i}.jsonl.kl.npz');q.update({n:v.astype(float) for n,v in zip(json.loads(str(z['names'][0])),z['kl'][0]) if n!='exact'})
    z=np.load(S.D+f'E-0194/b/rq328_h1r7_a50_{i}.jsonl.kl.npz');n=json.loads(str(z['names'][0]));q['SP328']=z['kl'][0][n.index('SP')].astype(float);pl[t]['reach']['SP328']=json.load(open('../plan328_h1r7_a50.json'))[t]['reach']['SP'];V.append(q)
A=list(V[0]);R={a:[pl[t]['reach'][a] for t in ids] for a in A};print('reach',R);print('m nats a token to own reach',{a:round(1e3*np.mean([v[a][:n].mean() for v,n in zip(V,R[a])]),2) for a in A})
def r(a,b,p=(1.25,98.75)): m=[min(x,y) for x,y in zip(R[a],R[b])];x,y=(np.array([v[k][:n].sum() for v,n in zip(V,m)]) for k in(a,b));h=(W@x)/(W@y);l,u=np.percentile(h,p);print(f'  {a} / {b} {x.sum()/y.sum():.3f} [{l:.3f}, {u:.3f}] lower in {(x<y).sum()} of 8 |',(x/y).round(2).tolist());return x.sum()/y.sum(),l,u
r('SP','SP328');c={k:r(k,'SP') for k in('SS','SB')};ch=[r('SB','SS')]
b=min(('SS','SB'),key=lambda k:c[k][0]);print('(1)','THE REPAIR PAYS in the real queue, for every arm' if c[b][0]<=.9 and c[b][2]<1 else 'no','| choice a head earns something:',all(x[2]<1 for x in ch))
ok=lambda j:c[j][0]<=.9 and c[j][2]<1
k='SB' if ok('SB') and (all(x[2]<1 for x in ch) or not ok('SS')) else 'SS' if ok('SS') else 'SP'
x={'SB':'b','SS':'s','SP':''}[k];print('code kept',k);q=[r(k,f'P{w}{x}') for w in(4,5,6)];z=max(q,key=lambda t:t[0]);print('(2) against the best of its three PM-KVQ arms at equal code:','ALLOCATION PAYS' if z[0]<=.9 and z[2]<1 else 'size only')
for a in('GC','GB'): r('SC' if a=='GC' else 'SB',a)
print('beside: the repair inside the rivals');[r(f'P{w}{x}',f'P{w}') for w in(4,5,6)];[r('SP',f'P{w}') for w in(4,5,6)]
