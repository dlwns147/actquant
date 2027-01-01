"""read417.py (host): step 417; rule = mk417.py (frozen). KL from b/rq417{L,,N}_i.jsonl.kl.npz, error parts from .st417.npz"""
import json,os,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';g=np.random.default_rng(0);res={}
for p,t in(('rq417L','LONG, real cuts (verdict)'),('rq417','SHORT, real cuts (beside)'),('rq417N','LONG, no cut')):
    Z=[];I=[];S=[];miss=[]
    for i in range(8):
        f=f'{D}{p}_{i}.jsonl'
        if not os.path.exists(f+'.kl.npz') or not os.path.exists(f+'.st417.npz'): miss.append(i);continue
        z=np.load(f+'.kl.npz');N=json.loads(str(z['names'][0]));T=int(np.isfinite(z['wbar'][0]).sum());k=z['kl'][0].astype(float)[:,:T];assert np.isfinite(k).all(),(p,i);Z.append(k);I.append(str(z['rids'][0]));y=np.load(f+'.st417.npz');S.append((list(y['arms']),y['st']))
    print('\n#####',t,'missing',miss or 'none')
    if not Z: continue
    ix={a:N.index(a) for a in N};X=np.stack([k.sum(1) for k in Z]);W=g.multinomial(len(Z),[1/len(Z)]*len(Z),20000)@X
    print('m nats a token',{a:round(1e3*X[:,ix[a]].sum()/sum(k.shape[1] for k in Z),3) for a in N})
    C=[('A/1','P/1'),('P/9','P/1'),('P/9','A/1')];L=np.stack([np.log(W[:,ix[a]]/W[:,ix[b]]) for a,b in C]);m=np.array([np.log(X[:,ix[a]].sum()/X[:,ix[b]].sum()) for a,b in C]);sd=L.std(1);q=np.quantile((np.abs(L-L.mean(1)[:,None])/sd[:,None]).max(0),.95)
    for (a,b),v,s in zip(C,m,sd): r=[round(float(x[ix[a]]/x[ix[b]]),2) for x in X];print(f'  {a} / {b} {np.exp(v):.3f} simultaneous [{np.exp(v-q*s):.3f}, {np.exp(v+q*s):.3f}] by text {r}');res[p,a,b]=(np.exp(v),np.exp(v+q*s))
    for k in range(4): h=lambda a:sum(z[ix[a],z.shape[1]*k//4:z.shape[1]*(k+1)//4].sum() for z in Z);print('   quarter',k+1,{a:round(h(a)/h('P/1'),3) for a in('A/1','P/9')})
    nw=min(s[1].shape[2] for s in S);A=S[0][0];st=np.stack([s[1][:,:,:nw] for s in S]);M=lambda x:np.median(x.reshape(-1,nw),0)
    for j,a in enumerate(A):
        x=st[:,j];print('  ',a,'median of heads and texts by window: error',np.round(M(x[...,0]/x[...,2]),4).tolist(),'\n      shrink',np.round(M(x[...,1]/x[...,2]),4).tolist(),'shrink part of |E|^2',np.round(M(x[...,1]**2/x[...,2]/x[...,0]),3).tolist(),'\n      loud share',np.round(M(x[...,3]/x[...,0]),3).tolist(),'(state %.2f)'%np.median(x[...,4]/x[...,2]),'read error',np.round(M(x[...,5]/x[...,7]),4).tolist())
    u,w=(st[:,A.index(a)] for a in('P/1','P/9'));d=M(u[...,1]/u[...,2])-M(w[...,1]/w[...,2]);c=M(u[...,3]/u[...,0])-M(w[...,3]/w[...,0]);h=M(u[...,1]**2/u[...,2]/u[...,0]);res[p,'F']=(np.abs(d).max(),h.max());res[p,'C']=np.abs(c).max()
if ('rq417L','A/1','P/1') in res:
    v,u=res['rq417L','A/1','P/1'];s=res.get(('rq417','A/1','P/1'),(9,))[0];n=res.get(('rq417N','A/1','P/1'),(9,))[0];print('\nFROZEN  W:','HOLDS -> answers' if v<=.7 and u<1 and s<1 else 'OUT' if v>=.9 else 'BETWEEN, no-cut set %.3f'%n)
    if ('rq417N','F') in res: a,b=res['rq417N','F'];print('        F:','ENDS' if a<.005 else 'HOLDS' if b>=.25 else 'OPEN','largest difference of the shrink %.4f, shrink part %.3f'%(a,b),'| C:','ENDS' if res['rq417N','C']<=.05 else 'OPEN',round(float(res['rq417N','C']),3))
