"""cohkv322.py KEY (host): KV units cut to 2 bit alone: measured KL (BF16, set A, up to 8 texts) against the own-text price as used (squares summed over read chunks of 128) and the coherent one (whole sum squared)"""
import json,sys,os,numpy as np,sol322b as S
from scipy.stats import spearmanr as sp
D=S.D;key=sys.argv[1];I=json.load(open(f'../info322_{key}.json'));M={};Q={}
for i,t in enumerate(I['A']):
    for p in('a','b','ap','aq','bp','bq'):
        f=D+f'E-0194/b/rs322_{key}_{i}{p}.jsonl.kl.npz'
        if os.path.exists(f):
            z=np.load(f)
            for n,y in zip(json.loads(str(z['names'][0]))[1:],z['kl'][0][1:]): M.setdefault(n,{})[i]=float(np.nanmean(y))
for f in range(4):
    z=np.load(D+f'E-0194/b/pr322b_{key}_{f}.jsonl.price.npz');rid=[str(r) for r in z['rids']]
    for i,t in enumerate(I['A']):
        if t in rid:
            a=[];
            for q in z.files:
                if q.startswith(f'kv_{rid.index(t)}_'): y=z[q][:,:,:,-1].astype(float).sum(-1);T=z['st_'+q[3:]].shape[-1]*9;a.append((.5*(y**2).sum(-1)/T,.5*y.sum(-1)**2/T))
            Q[i]=np.array(a).mean(0)
U=[n for n in M if n[0]!='s'];J=sorted(Q);print(U[:3],len(U),'texts',J)
k=lambda n:tuple(map(int,n.split('|')[1:]))
Y=np.array([[M[n][i] for i in J] for n in U]);A,B=(np.array([[Q[i][c][k(n)] for i in J] for n in U]) for c in(0,1))
for s,X in(('chunks apart (now)',A),('coherent',B)): r=Y.mean(1)/X.mean(1);print(s,'rank %.3f'%sp(X.mean(1),Y.mean(1))[0],'sum measured/forecast %.2f'%(Y.sum()/X.sum()),'by unit median %.2f, 10-90 %% %.2f %.2f'%(np.median(r),*np.quantile(r,[.1,.9])),'units in [.5,2]: %d of %d'%(((r>.5)&(r<2)).sum(),len(r)))
