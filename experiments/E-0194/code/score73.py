"""score73.py: step 73. Closing chance on fixed text: S = 100 x sum of the sampler's conditional chance of </think> (mix73.py, .cp.npz), paired by text; Q = 100 (1 - prod(1 - c)) and raw hazard beside it; checks: replayed against stored token log-probabilities on own text, mean S against the share closed there. Host"""
import json,glob,numpy as np   # st[i] is the prediction of token i + 1
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';jl=lambda f:map(json.loads,open(f));N=['Fc','C1','C2','K1','Hc','G1','J1'];rg=np.random.default_rng(0);X={};Y={};H={};W={};K={};LP={}
for n in N:
    Z=np.load(D+f'E-0191/out/f/t73_{n}.jsonl.cp.npz')
    for r in jl(D+f'E-0191/out/f/t73_{n}.jsonl'):
        k=r['group'];s=np.array(r['st'],float);t=r['t_b'];assert len(s)>=t-1,(n,k,len(s),t);s=s[:t-1];W[k]=r['meta']['writer'];K[k]=r['meta']['closed']
        if K[k]: assert abs(s[-1,0]-s[-1,1])<1e-3,(k,s[-1])
        p=np.clip(np.exp(s[:,1]),0,1-1e-9);z=Z[r['rid']];assert (z[:,0]==np.arange(len(z))).all() and len(z)>=t;z=z[:t,1];X.setdefault(n,{})[k]=100*z.sum();Y.setdefault(n,{})[k]=100*(1-np.exp(np.log1p(-np.clip(z,0,1-1e-9)).sum()));H.setdefault(n,{})[k]=p.sum();LP.setdefault(n,{})[k]=s[:,0]
I=sorted(X['Fc']);assert all(sorted(X[n])==I for n in N) and len(I)==137;w=np.array([W[k] for k in I]);cl=np.array([100.*K[k] for k in I]);A={n:np.array([X[n][k] for k in I]) for n in N};B={n:np.array([Y[n][k] for k in I]) for n in N}
c=lambda d:(lambda j:(d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))))(rg.integers(0,len(d),(10000,len(d))));q=lambda t:'%+.1f [%.1f, %.1f]'%t
for n,a in(('Fc','F1u'),('Hc','HC')):
    st={r['group']:np.array(r['st'],float)[:,0] for f in sorted(glob.glob(D+f'E-0194/b/{a}_0[0-7].jsonl')) for r in jl(f) if r['group'] in X[n] and W[r['group']]==a};df=np.concatenate([np.abs(LP[n][k]-st[k][:len(LP[n][k])]) for k in st]);m=w==a;print('check',n,'own texts',int(m.sum()),'median |replayed - stored| %.4f, 95th %.3f'%(np.median(df),np.percentile(df,95)),'| mean S %.1f, closed there %.1f, S - closed'%(A[n][m].mean(),cl[m].mean()),q(c((A[n]-cl)[m])))
for nm,m in(('all',w!=''),('texts by F1u',w=='F1u'),('texts by HC',w=='HC'),('still thinking at 4,096',cl==0)):
    hz=lambda a,b:np.exp(np.log(sum(H[a][k] for k,u in zip(I,m) if u)/sum(H[b][k] for k,u in zip(I,m) if u)))
    print(nm,int(m.sum()),'mean S',' '.join('%s %.1f'%(n,A[n][m].mean()) for n in N),'| Q',' '.join('%s %.1f'%(n,B[n][m].mean()) for n in N),'| Q: C1-Fc',q(c((B['C1']-B['Fc'])[m])),'G1-Hc',q(c((B['G1']-B['Hc'])[m])),'|',' '.join(f'{a}-{b} {q(c((A[a]-A[b])[m]))} (hazard x{hz(a,b):.2f})' for a,b in(('C1','Fc'),('C2','Fc'),('K1','Fc'),('G1','Hc'),('J1','Hc'),('Hc','Fc'))),'| C1 less G1',q(c((A['C1']-A['Fc']-A['G1']+A['Hc'])[m])),'K1 less J1',q(c((A['K1']-A['Fc']-A['J1']+A['Hc'])[m])))
a=c(A['C1']-A['Fc']);d=c(A['C1']-A['Fc']-A['G1']+A['Hc']);print('FROZEN:','SHOWS' if a[0]>=5 and a[1]>0 and d[1]>0 else 'THROUGH THE TEXT' if a[0]<2.5 and a[2]<5 else 'OPEN')
