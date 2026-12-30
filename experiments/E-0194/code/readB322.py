"""readB322.py [50 60 8k] (host): i20 (B), (C), rules frozen in mk322p.py; written 12-31 06:33 before any output was read. KL summed over a text and over the texts; interval = bootstrap over the 8 texts, 97.5 % / 2.5 %"""
import json,sys,numpy as np,sol322c as S
TG=sys.argv[1:] or ['50','60','8k'];W=np.random.default_rng(0).multinomial(8,[1/8]*8,20000);V={}
for g in TG:
    K=[];ids=[]
    for i in range(8):
        z=np.load(S.D+f'E-0194/b/rr322p{g}_{i}.jsonl.kl.npz');q=dict(zip(json.loads(str(z['names'][0])),z['kl'][0].astype(float)));assert all(np.isfinite(v).all() for v in q.values()),(g,i);K.append({a:v.sum() for a,v in q.items()});n=len(q['J']);ids.append(str(z['rids'][0])[:5] if 'rids' in z.files else str(i))
    A={a:np.array([k[a] for k in K]) for a in K[0]}
    def r(a,b): q=(W@A[a])/(W@A[b]);return A[a].sum()/A[b].sum(),*np.percentile(q,[2.5,97.5]),int((A[a]>A[b]).sum())
    f=lambda a,b:'%s / %s %.3f [%.3f, %.3f], higher in %d of 8'%(a,b,*r(a,b))
    best='J' if A['J'].sum()<=A['G2'].sum() else 'G2';bas='SP' if A['SP'].sum()<=A['SR'].sum() else 'SR';print(f'== {g}: J {A["J"].sum()/8/n*1e3:.2f} m nats a token, exact row {A["exact"].sum()/8/n*1e3:.3f} | by text '+str({a:(v/n*1e3).round(1).tolist() for a,v in A.items()}))
    for a,b in(('SP',best),('SP','J'),('G2','J'),('S2','G2'),('FQ','J'),('SP','FQ'),('SB','SP'),('SR','SP'),('SB',bas)): print('  ',f(a,b))
    b,c=r('SP',best),r('SB',bas);V[g]=r('SP','J');print('   (B)','NEW SCORE HERE' if b[0]<=.9 and b[2]<1 else 'not met',f'(against {best})','| (C)','BASIS A HEAD' if c[0]<=.95 and c[2]<1 else 'one basis a model',f'(against {bas})')
if len(V)==3: print('TIE of SP and J at all three settings' if all(v[1]<=1<=v[2] for v in V.values()) else 'SP and J differ somewhere')
