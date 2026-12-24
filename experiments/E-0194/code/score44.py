"""score44.py: step 44. A(head, width) = mean over texts of max(dH_A, 0), dH_A = first-order rise of -log p of the answer's structural tokens under the head's own uniform-map law (a44_q*.npz, tap194a.py); plan value = sum over heads at the plan's widths. Frozen: USABLE if A(F1) largest of {F1,F0,HX1017,DB7,D9,C9} and >= 1.25 x A(F0), and E77 above S77. Text bootstrap 5,000. Also printed, not in the rule: signed sum, per depth band, F1R"""
import numpy as np,torch,glob
R='/SSD/actquant_rloop/';BW=np.array([2,3,4,6,8]);q=[np.load(f) for f in sorted(glob.glob(R+'E-0194/a44_q*.npz'))];LN=[str(x) for x in q[0]['laws']];assert all([str(x) for x in y['laws']]==LN for y in q)
E={n:np.concatenate([y['E'][i] for y in q]).astype(float).reshape(-1,768) for i,n in enumerate(LN)};H=np.concatenate([y['H'] for y in q]);rid=[str(r) for y in q for r in y['rid']];assert len(set(rid))==len(rid);n=len(H);print('texts',n,'parts',len(q),'H of the exact text, percentiles 10 50 90',np.percentile(H,[10,50,90]).round(3).tolist())
bad=[i for i in range(n) if not all(np.isfinite(E[k][i]).all() for k in E)];print('texts not finite',len(bad))
rg=np.random.default_rng(0);J=rg.integers(0,n,(5000,n));P={**{k:f'E-0194/{k}.pt' for k in('F1','F0','F1R','D9','C9')},'HX1017':'E-0183/plans/HX1017.pt','DB7':'E-0189/plans/DB7.pt'}
def wd(f): p=torch.load(R+f,weights_only=False,map_location='cpu')['plan'];return np.concatenate([np.asarray(p[k][0]) for k in sorted(p)]).astype(int)
U=np.stack([E[f'U{w}'] for w in BW],2);X={k:U[:,np.arange(768),np.searchsorted(BW,wd(f))] for k,f in P.items()};X.update({k:E[k] for k in('E77','S77')})
A={k:np.maximum(x,0).sum(1) for k,x in X.items()};S={k:x.sum(1) for k,x in X.items()};ci=lambda v:'%.3f [%.3f, %.3f]'%(v.mean(),*np.percentile(v[J].mean(1),[2.5,97.5]))
for k in A: x=np.maximum(X[k],0);print(f'{k:7} A',ci(A[k]),'signed',ci(S[k]),'median text %.3f'%np.median(A[k]),'layers 0-9 / 10-17 / 18-23',[round(float(x[:,a*32:b*32].sum(1).mean()),3) for a,b in((0,10),(10,18),(18,24))],'largest text share %.2f'%(A[k].max()/A[k].sum()))
for w in BW: print('width',w,'all heads A %.3f'%np.maximum(E[f'U{w}'],0).sum(1).mean())
g=['F1','F0','HX1017','DB7','D9','C9'];r=A['F1'].mean()/A['F0'].mean();rb=A['F1'][J].mean(1)/A['F0'][J].mean(1);big=max(g,key=lambda k:A[k].mean())=='F1';ex=A['E77'].mean()>A['S77'].mean()
print('A(F1)/A(F0) %.2f [%.2f, %.2f]'%(r,*np.percentile(rb,[2.5,97.5])),'F1 largest',big,'E77 above S77',ex,'->','USABLE' if big and r>=1.25 and ex else 'NOT USABLE: no F2 from it')
