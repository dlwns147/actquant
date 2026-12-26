"""read130.py (host): step 130, frozen reading of plan.md, written before any output: M = probability lost at sure own tokens (p >= .99 in the exact run) x 100, equal weight a window, per whole plan, against the slip on 96 puzzles on file (score114 / 117 measures); rivals: gradient price with equal window weight (price103's deployed channels, own labels), mean KL. Bootstrap over windows"""
import os,glob,numpy as np
from scipy.stats import spearmanr
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';H=os.path.dirname(os.path.abspath(__file__));Z={}
for f in sorted(glob.glob(A+'E-0191/out/f/p130_w12*.npz')):
    z=np.load(f);sp=os.path.basename(f).split('_')[1];assert z['ok'];nm=[str(x) for x in z['names']]
    for i,r in enumerate(z['rids']): Z[sp,str(r)]=(z['lo'][i].astype(float),z['kl'][i].astype(float))
assert len(Z)==32,('NOT COMPLETE, nothing is read',len(Z));K=sorted(Z);p=lambda x:1/(1+np.exp(-x));ix={n:i for i,n in enumerate(nm)}
s=open(H+'/score114.py').read();N_="N='HXu HXp I7 G7 G8 A2 A2p DBu DBp U4S'.split()";assert N_ in s;T17=('E32','W32','W16b','P32','V32','V7','O7','C7','W7')
FN=dict(HX='HXp',DB7='DBp',A2='A2p');PL=[n for n in nm if n not in('zero','zero2','I7_55','I7_57')];s=s.replace(N_,'N=%r'%[FN.get(n,n) for n in PL]).replace("f'E-0194/b/t114_{a}_{i}.jsonl'","('E-0194/b/t117_%%s_%%d.jsonl' if a in %r else 'E-0194/b/t114_%%s_%%d.jsonl')%%(a,i)"%(T17,))
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(s[:s.index("if 'HXu' in D:")])
S=np.array([D[FN.get(n,n)][zb,5].mean() for n in PL])
M=np.array([[(100*(p(Z[k][0][0])-p(Z[k][0][ix[n]]))[p(Z[k][0][0])>=.99]).sum() for n in nm] for k in K]);KL=np.array([[Z[k][1][ix[n]].mean()*1e3 for n in nm] for k in K]);ns=[int((p(Z[k][0][0])>=.99).sum()) for k in K]
q={}
for sp in('w122','w125'):
    for g in('0-8','8-16'):
        z=np.load(A+f"E-0191/out/f/{dict(w122='p122',w125='p125')[sp]}_own_{g}.npz")
        for i,r in enumerate(z['rids']): c=np.nanmean(z['st_G'][i][...,:2].sum(-1).reshape(-1,768,5),0);q[sp,str(r)]=c/(c[:,0]-c[:,4]).sum()
import torch
b=lambda f:(lambda y:np.stack([np.asarray(y[j][0]) for j in sorted(y)]).astype(int).ravel())(torch.load(A+f,map_location='cpu',weights_only=False)['plan'])
W=[2,3,4,6,8];B=[np.searchsorted(W,b(dict(HX='E-0183/plans/HX1017.pt',DB7='E-0189/plans/DB7.pt').get(n,f'E-0194/{n}.pt'))) for n in PL];assert set(q)==set(K),(sorted(q)[:3],K[:3]);G=np.array([[q[k][np.arange(768),o].sum() for o in B] for k in K]);j=[ix[n] for n in PL]
r=lambda X:spearmanr(X.mean(0),S)[0];print('sure tokens a window, median',np.median(ns));print('plan | puzzle slip | M | gradient | KL')
for a,n in sorted(enumerate(PL),key=lambda t:S[t[0]]): print(f'{n:5s} {S[a]:6.1f} {M[:,j[a]].mean():8.2f} {G[:,a].mean():7.4f} {KL[:,j[a]].mean():7.1f}')
g=np.random.default_rng(0).integers(0,32,(4000,32));bo=np.array([[r(M[i][:,j]),r(G[i]),r(KL[i][:,j])] for i in g]);c=lambda v:'[%.2f, %.2f]'%tuple(np.percentile(v,(2.5,97.5)))
rm,rg,rk=r(M[:,j]),r(G),r(KL[:,j]);print(f'Spearman with slip: M {rm:.2f} {c(bo[:,0])} | gradient {rg:.2f} {c(bo[:,1])} | KL {rk:.2f} {c(bo[:,2])} | M - gradient {rm-rg:+.2f} {c(bo[:,0]-bo[:,1])}')
rank=1+int((M[:,j].mean(0)<M[:,ix['HX']].mean()).sum());a,b_=M[:,ix['I7_55']],M[:,ix['I7_57']];ra=np.array([a[i].mean()/b_[i].mean() for i in g]);print('HX1017 rank by M',rank,'| the 55',round(a.mean(),2),'the 57',round(b_.mean(),2),'share of windows with slip > 5:',{n:int((M[:,ix[n]]>5).sum()) for n in nm})
print('FROZEN:','ORDERS' if rm>=.8 and rank<=2 else 'KILLED on WikiText' if rank>4 or rm<.5 else 'OPEN','|','BETTER THAN THE GRADIENT' if rm-rg>=.1 and np.percentile(bo[:,0]-bo[:,1],2.5)>0 else 'not better than the gradient','|','SEES THE 55' if b_.mean()>0 and a.mean()>2*b_.mean() and np.percentile(ra,2.5)>1 else 'does not see the 55')
