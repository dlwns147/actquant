"""sel194.py (post hoc, step 20 read): which accuracy-free numbers of a head separate HX1017's 22 from the 22 control heads (same layer, like memory, same loss), and where S77 lies. E = effect of 5 % loss of old content on the log closing hazard (step 9), random and selected texts; AUC and paired sign counts; size of the loss-weighted sums"""
import numpy as np,glob
R='/SSD/actquant_rloop/';C=R+'E-0191/out/coef/';z=np.load(C+'RES16.npz');T=z['D22']<0;K=z['D22c']<0;m=z['mem'];S=np.load(C+'S77_lin.npz')['a']<0;O=~T&~K
def ld(p): Z=[np.load(f) for f in sorted(glob.glob(R+'E-0194/'+p))];return np.concatenate([q['E'] for q in Z],1).astype(float),np.concatenate([q['H'] for q in Z])
E,H=ld('r9_q*.npz');E1,H1=ld('t9_q*.npz');rg=np.random.default_rng(0);auc=lambda x,a,b:(x[a][:,None]>x[b][None]).mean()+.5*(x[a][:,None]==x[b][None]).mean()
for n,e in(('random',E[0]),('selected',E1[0])):
    x=e.mean(0);sd=e.std(0,ddof=1)/np.sqrt(len(e));j=rg.integers(0,len(e),(4000,len(e)));d=(e*T).sum((1,2))-(e*K).sum((1,2))
    print(f'{n} texts {len(e)}: sum over the 22 {x[T].sum():+.3f}, control {x[K].sum():+.3f}, difference {d.mean():+.3f} [{np.percentile(d[j].mean(1),2.5):+.3f}, {np.percentile(d[j].mean(1),97.5):+.3f}]; S77 {x[S].sum():+.3f}; AUC 22 v control {auc(x,T,K):.2f}, 22 v all other {auc(x,T,O|K):.2f}; rank of the 22 (1 = most helpful of 768) {sorted((768-np.argsort(np.argsort(x.ravel()))[T.ravel()]).tolist())}; control {sorted((768-np.argsort(np.argsort(x.ravel()))[K.ravel()]).tolist())}')
    o=np.argsort(-x.ravel())[:22];print('  top 22 by E: of the 22',int(T.ravel()[o].sum()),'of S77',int(S.ravel()[o].sum()),'sum',x.ravel()[o].sum().round(2),'heads with |E| > 2 se',int((abs(x)>2*sd).sum()))
print('memory median: 22',np.median(m[T]).round(),'control',np.median(m[K]).round(),'AUC',auc(m,T,K).round(2))
g=np.load(R+'work/rloop/experiments/E-0191/calls/law_out/HX1017_ou.jsonl.gain.npz')['gram'].astype(float).sum(0);w=g[...,1,1]/g[...,0,0];print('write size / state size (log10) median: 22',np.log10(np.median(w[T])).round(2),'control',np.log10(np.median(w[K])).round(2),'AUC',auc(w,T,K).round(2))
