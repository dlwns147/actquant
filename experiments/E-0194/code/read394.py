"""read394.py (host): frozen reading of mk394.py"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';X=[];C=[]
for i in range(8):
    z=np.load(D+f'rq394_{i}.jsonl.kl.npz');N=json.loads(str(z['names'][0]));k=z['kl'][0].astype(float);X.append(np.nansum(k,1));C.append((~np.isfinite(k)).sum(1)>(~np.isfinite(k[0])).sum())
    q=np.load(D+f'rq373_{i}.jsonl.kl.npz');M=json.loads(str(q['names'][0]));print(i,str(z['rids'][0]),'n3/1 here / step 373 %.3f'%(X[-1][N.index('n3/1')]/np.nansum(q['kl'][0][M.index('n3/1')].astype(float))))
X=np.stack(X);print('not finite:',[(N[j],int(c)) for j,c in enumerate(np.stack(C).sum(0)) if c]);W=np.random.default_rng(0).multinomial(8,[1/8]*8,20000);S=W@X;ix={n:i for i,n in enumerate(N)}
print('m nats a token',{a:round(float(X[:,ix[a]].sum()/8/3.072),2) for a in N})
def T(t,cells):
    P=np.array([X[:,ix[a]].sum()/X[:,ix[b]].sum() for a,b in cells]);B=np.log(np.stack([S[:,ix[a]]/S[:,ix[b]] for a,b in cells],1));se=B.std(0).clip(1e-9);q=np.quantile((abs(B-np.log(P))/se).max(1),.95);print(t)
    for (a,b),p,s in zip(cells,P,se): l,u=p*np.exp(-q*s),p*np.exp(q*s);print(f'  {a} / {b} {p:.3f} [{l:.3f}, {u:.3f}]','LOWER' if u<1 else 'HIGHER' if l>1 else 'open',f'{int((X[:,ix[a]]<X[:,ix[b]]).sum())} of 8 lower')
T('CONTROL',[('s4/1','n4/1'),('s3/1','n3/1')])
for a,b in(('z','n'),('g','n'),('g','z')): T(f'{a} / {b}',[(f'{a}{w}/{r}',f'{b}{w}/{r}') for r in '19' for w in(8,6,4,3,2)])
