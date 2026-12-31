"""read345.py (host): step 345, rules frozen in mk345.py; written before output"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';pl=json.load(open('../plan328_h1r7_a50.json'));W=np.random.default_rng(0).multinomial(8,[1/8]*8,20000);X=[];ids=[];n=('E8','E8w','Qo','E8i','SPi','SP')
def rd(f,r): z=np.load(D+f);return {a:v[:r].astype(float).sum() for a,v in zip(json.loads(str(z['names'][0])),z['kl'][0])}
for i in range(8):
    t=str(np.load(D+f'rq345_h1r7_{i}.jsonl.kl.npz')['rids'][0]);r=pl[t]['reach']['SP'];q=rd(f'rq345_h1r7_{i}.jsonl.kl.npz',r);q['SP']=rd(f'rq338_h1r7_a50_{i}.jsonl.kl.npz',r)['SP'];X.append([q[a] for a in n]);ids.append(t);print(t,dict(zip(n,np.round(X[-1],1).tolist())),'| E8 in step 341 %.1f'%rd(f'rq341_h1r7_{i}.jsonl.kl.npz',r)['E8'],'| exact %.4f'%q['exact'])
X=np.array(X);k=[j for j,t in enumerate(ids) if t[:3]=='cnt'];o=[j for j in range(8) if j not in k];Z={}
for m,a,b in(('waiting writes alone Qo / E8',2,0),('matrix codes alone E8w / E8',1,0),('INT8 writes E8i / E8',3,0),('our queue with INT8 writes SPi / SP',4,5)):
    f=lambda x:x[...,a]/x[...,b];v=f(X.sum(0));lo,hi=np.percentile(f(W@X),[2.5,97.5]);Z[m[:2]]=v,lo,hi;print(f'{m} {v:.3f} [{lo:.3f}, {hi:.3f}] | counters {f(X[k].sum(0)):.3f}, others {f(X[o].sum(0)):.3f} | texts below 1: {(f(X)<1).sum()} of 8')
c=[w for w,q in(('waiting writes','wa'),('matrix codes','ma')) if Z[q][0]>=.5 and Z[q][1]>.33];print('FROZEN cause:',c or 'neither alone','| worth:','LEVER' if Z['ou'][0]<=.9 and Z['ou'][2]<1 else 'no lever at 10 %')
