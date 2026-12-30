"""read323q.py KEY TAG (host): step 323 Q, rules frozen in mk323q.py; written 12-31 07:4x before any output"""
import json,sys,numpy as np,sol322c as S
K,TAG=sys.argv[1:3];pl=json.load(open(f'../plan323_{K}_{TAG}.json'));W=np.random.default_rng(0).multinomial(8,[1/8]*8,20000);V=[];ids=list(pl)
for i,t in enumerate(ids):
    z=np.load(S.D+f'E-0194/b/rq323_{K}_{TAG}_{i}.jsonl.kl.npz');q=dict(zip(json.loads(str(z['names'][0])),z['kl'][0].astype(float)));assert all(np.isfinite(v).all() for v in q.values()),t;V.append(q)
def r(a,b,ix=None):
    n=[min(pl[t]['reach'][x] for x in(a,b)) for t in ids];x=np.array([v[a][:m].sum() for v,m in zip(V,n)]);y=np.array([v[b][:m].sum() for v,m in zip(V,n)]);h=(W@x)/(W@y);return x.sum()/y.sum(),*np.percentile(h,[2.5,97.5]),int((x<y).sum()),(x/y).round(2).tolist()
A=[a for a in V[0] if a!='exact' and all(a in v for v in V)];pf=[i for i,v in enumerate(V) if 'PF' in v];print(K,TAG,'exact row largest',max(np.abs(v['exact']).max() for v in V),'| reach (smallest)',{a:min(pl[t]['reach'][a] for t in ids) for a in A});print('m nats a token to own reach',{a:round(1e3*np.mean([v[a][:pl[t]['reach'][a]].mean() for v,t in zip(V,ids)]),2) for a in A});print('texts',ids)
for a,b in(('SP','G2'),('SPf','Gf'),('SPf','SP'),('SP','J'),('SP','FQ'),('SR','SP'),('SR','G2'),('SP','P4'),('SP','P5'),('SP','P6'),('SPf','P4'),('G2','P4'),('SR','P4')):
    if a in A and b in A: print('  %s / %s %.3f [%.3f, %.3f], lower in %d of 8 | by text %s'%(a,b,*r(a,b)))
x=[r('SP','G2'),r('SPf','Gf')]
if pf: print('  SP / PF on the',len(pf),'texts where a fixed state lasts:',[round(float(V[i]['SP'].sum()/V[i]['PF'].sum()),3) for i in pf])
x=x;b=min(x);print('FROZEN:','THE SCORE CARRIES' if b[0]<=.9 and b[2]<1 else 'does not carry' if b[2]>=1 else 'smaller than .10, told so')
