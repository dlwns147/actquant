"""read341.py (host): step 341, rules frozen in mk341.py; written before output"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';pl=json.load(open('../plan328_h1r7_a50.json'));W=np.random.default_rng(0).multinomial(8,[1/8]*8,20000);X=[];ids=[];n=('E8','Z4','C8','Z6','Z8')
for i in range(8):
    z=np.load(D+f'E-0194/b/rq341_h1r7_{i}.jsonl.kl.npz');t=str(z['rids'][0]);r=pl[t]['reach']['SP'];q={a:v[:r].astype(float) for a,v in zip(json.loads(str(z['names'][0])),z['kl'][0])};o=np.load(D+f'E-0194/b/rq338_h1r7_a50_{i}.jsonl.kl.npz');c=dict(zip(json.loads(str(o['names'][0])),o['kl'][0]))['C8'][:r].sum();X.append([q[a].sum() for a in n]);ids.append(t);print(t,'KL sum',dict(zip(n,np.round(X[-1],1).tolist())),'| C8 in step 338 %.1f'%c,'| exact %.4f'%q['exact'].sum(),'| tokens',r)
X=np.array(X);f=lambda x:np.stack([x[...,0]/x[...,2],x[...,1]/x[...,2],1-(x[...,0]+x[...,1])/x[...,2],x[...,3]/x[...,1],x[...,4]/x[...,1]],-1);k=[j for j,t in enumerate(ids) if t[:3]=='cnt'];o=[j for j in range(8) if j not in k];b=f(W@X);v=f(X.sum(0))
for j,a in enumerate(('state share','KV share','together','Z6 / Z4','Z8 / Z4')): lo,hi=np.percentile(b[:,j],[2.5,97.5]);print(f'{a} {v[j]:.3f} [{lo:.3f}, {hi:.3f}] | counters {f(X[k].sum(0))[j]:.3f}, others {f(X[o].sum(0))[j]:.3f}','<- THE PART' if j<2 and v[j]>=.5 and lo>.33 else '')
