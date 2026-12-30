"""diag323.py KEY (host): stored-path price against the measured whole-state rows of set A (hy322a_KEY, once in 9), text by text; and where the forecast sits: heads, folds, draws"""
import json,sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';K=sys.argv[1];SW=[8,6,4,3,2];M={}
for i in range(4):
    z=np.load(D+f'E-0194/b/hy322a_{K}_{i}.jsonl.kl.npz');s=json.load(open(D+f'E-0191/specs/hy322a_{K}_{i}.json'))
    for r,k in zip(s['rows'],z['kl']): M[r['rid']]=np.array([k[j].mean() for b in SW for j,a in enumerate(s['arms']) if a==[b,9]],float)
A={};G={};O={}
for i in range(4):
    try: z=np.load(D+f'E-0194/b/pr322l_{K}_{i}.jsonl.price.npz')
    except FileNotFoundError: print('part',i,'not there');continue
    r=[str(x) for x in z['rids']]
    for q in z.files:
        t=r[int(q.split('_')[1])] if q[:3] in('sp_','st_') else None
        if q[:3]=='sp_': x=z[q].astype(float);T=x.shape[-1]*9-9;A.setdefault(t,[]).append(.5*x.sum(-1)**2/T);G.setdefault(t,[]).append(.5*(x[:,:,0].sum((0,1))).sum(-1)**2/T)
        if q[:3]=='st_': x=z[q].astype(float);O.setdefault(t,[]).append((.5*(x**2).sum(-1)/T if 0 else .5*(x**2).sum(-1)/(x.shape[-1]*9)).sum((0,1)))
f=lambda v:' '.join('%.3g'%y for y in v)
for t in A:
    a=np.mean(A[t],0);s=a[:,:,0].sum((0,1));print(t,'| stored',f(s),'| all heads summed first',f(np.mean(G[t],0)),'| old',f(np.mean(O[t],0)),'| rotated',f(a[:,:,1].sum((0,1))),'| MEASURED',f(M[t]) if t in M else '-','| measured / stored',f(M[t]/s) if t in M else '-')
    h=a[:,:,0,2].ravel();o=np.argsort(-h)[:6];print('     4 bit: share of the 6 dearest heads',[(int(i//a.shape[1]),int(i%a.shape[1]),round(h[i]/h.sum(),2)) for i in o])
