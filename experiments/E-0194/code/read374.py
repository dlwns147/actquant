"""read374.py (host): step 374, rules frozen in mk374.py; written before any output"""
import json,numpy as np,sol322c as S
pl=json.load(open('../plan374.json'));ids=list(pl);W=np.random.default_rng(0).multinomial(8,[1/8]*8,20000);V=[];O=[]
for i,t in enumerate(ids):
    z=np.load(S.D+f'E-0194/b/rq374_{i}.jsonl.kl.npz');V.append({n:v.astype(float) for n,v in zip(json.loads(str(z['names'][0])),z['kl'][0])});z=np.load(S.D+f'E-0194/b/rq363q_h1r7_a{i}.jsonl.kl.npz');O.append(z['kl'][0][json.loads(str(z['names'][0])).index('SS')].astype(float))
R=[pl[t] for t in ids];f=lambda i,a,n:np.mean([V[i][b][:n].sum() for b in a]);print('m nats a token',{a:round(1e3*np.mean([V[i][a][:R[i][a[:2]]].mean() for i in range(8)]),2) for a in V[0] if a!='exact'},'| SS of step 363',round(1e3*np.mean([O[i][:R[i]['SS']].mean() for i in range(8)]),2))
def r(t,a,b,old=False):
    m=[min([R[i][x[:2]] for x in a]+[R[i][x[:2]] for x in b]) for i in range(8)];x=np.array([f(i,a,m[i]) for i in range(8)]);y=np.array([O[i][:m[i]].sum() if old else f(i,b,m[i]) for i in range(8)]);l,u=np.percentile((W@x)/(W@y),[2.5,97.5]);print(f'  {t} {x.sum()/y.sum():.3f} [{l:.3f}, {u:.3f}] lower in {(x<y).sum()} of 8 |',(x/y).round(2).tolist());return x.sum()/y.sum(),l,u
q=r('SS here / SS of step 363',['SS'],['SS'],True);r('repeat DS+ / DS',['DS+'],['DS']);r('repeat CS+ / CS',['CS+'],['CS']);h=r('HEAD ORDER DS / CS',['DS','DS+'],['CS','CS+']);r('SS / DS (the same counts, our own hand-out)',['SS'],['DS','DS+']);r('order and counts SS / GS',['SS'],['GS'])
print('FROZEN:','NOT READ, the program does not repeat step 363' if not .8<=q[0]<=1.25 else 'our price is credited with the choice of heads' if h[0]<=.9 and h[2]<1 else 'a size only' if h[2]<1 else 'not credited')
