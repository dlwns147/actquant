"""read338.py (host): step 338, rules frozen in mk338.py; written before output"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';pl=json.load(open('../plan328_h1r7_a50.json'));W=np.random.default_rng(0).multinomial(8,[1/8]*8,20000);X=[];ids=[]
for i in range(8):
    z=np.load(D+f'E-0194/b/rq338_h1r7_a50_{i}.jsonl.kl.npz');t=str(z['rids'][0]);r=pl[t]['reach']['SP'];q={n:v[:r].astype(float) for n,v in zip(json.loads(str(z['names'][0])),z['kl'][0])};o=np.load(D+f'E-0194/b/rq328_h1r7_a50_{i}.jsonl.kl.npz');s=dict(zip(json.loads(str(o['names'][0])),o['kl'][0]))['SP'][:r].sum();X.append([q[a].sum() for a in('C8','S8','K4','SP')]);ids.append(t);print(t,'KL sum C8 S8 K4 SP',np.round(X[-1],1),'| SP in step 328 %.1f'%s,'| exact row %.4f'%q['exact'].sum())
X=np.array(X);f=lambda x:np.stack([x[...,0],x[...,2]-x[...,0],x[...,1]-x[...,0],x[...,3]-x[...,1]-x[...,2]+x[...,0]],-1)/x[...,3:4];c=[k for k,t in enumerate(ids) if t[:3]=='cnt'];o=[k for k in range(8) if k not in c];b=f(W@X);v=f(X.sum(0));n=('start','state','KV','interaction')
for j,a in enumerate(n): lo,hi=np.percentile(b[:,j],[2.5,97.5]);print(f'{a}: share {v[j]:.3f} [{lo:.3f}, {hi:.3f}] | counters {f(X[c].sum(0))[j]:.3f}, others {f(X[o].sum(0))[j]:.3f}','<- THE PART' if j<3 and v[j]>=.5 and lo>.33 else '<- TOGETHER' if j==3 and v[j]>=.2 and lo>0 else '')
