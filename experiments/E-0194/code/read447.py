"""read447.py (host): step 447; rule = mk447.py (frozen)"""
import json,os,warnings,numpy as np;warnings.filterwarnings('ignore')
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';g=np.random.default_rng(0);r={}
for p,t in(('rq447L','REAL CUTS (the working method\'s)'),('rq447N','NO CUT')):
    Z=[];S=[];miss=[]
    for i in range(8):
        f=f'{D}{p}_{i}.jsonl'
        if not os.path.exists(f+'.st447.npz'): miss.append(i);continue
        z=np.load(f+'.kl.npz');N=json.loads(str(z['names'][0]));k=z['kl'][0].astype(float)[:,:int(np.isfinite(z['wbar'][0]).sum())];print(i,{a:int((~np.isfinite(k[j])).sum()) for j,a in enumerate(N)}) if not np.isfinite(k).all() else 0;Z.append(k);S.append(np.load(f+'.st447.npz'))
    print('\n#####',t,'missing',miss or 'none');ix={a:N.index(a) for a in N};X=np.stack([k.sum(1) for k in Z]);W=g.multinomial(len(Z),[1/len(Z)]*len(Z),20000)@X
    print('m nats a token',{a:round(float(1e3*X[:,ix[a]].sum()/sum(k.shape[1] for k in Z)),3) for a in N});C=[('L/1','P/1'),('L/1','C/1'),('C/1','P/1'),('J/1','P/1'),('P/9','P/1')]
    L=np.stack([np.log(W[:,ix[a]]/W[:,ix[b]]) for a,b in C]);sd=L.std(1);q=np.quantile((np.abs(L-L.mean(1)[:,None])/sd[:,None]).max(0),.95)
    for (a,b),s in zip(C,sd): v=np.log(X[:,ix[a]].sum()/X[:,ix[b]].sum());print(f'  {a} / {b} {np.exp(v):.3f} simultaneous [{np.exp(v-q*s):.3f}, {np.exp(v+q*s):.3f}] by text {[round(float(x[ix[a]]/x[ix[b]]),2) for x in X]}');r[p[5],a[0]+b[0]+a[2]]=(np.exp(v),np.exp(v+q*s))
    n=min(s['st'].shape[2] for s in S);st=np.stack([s['st'][:,:,:n] for s in S])
    for j,a in enumerate(S[0]['arms']): x=st[:,j].reshape(-1,n,9);print('  ',a,'squared error',np.round(np.nanmedian(x[...,0]/x[...,2],0)[::2],4).tolist(),'read',np.round(np.nanmedian(x[...,5]/x[...,7],0)[::2],4).tolist())
print('\nFROZEN:','DEAD' if any(r[s,'LP1'][1]>=.9 or r[s,'LC1'][1]>=1 for s in 'LN') else 'PASS')
