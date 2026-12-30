"""readA322.py (host): i20 (A), frozen in mk322l.py: one 2-bit cut a head in FP32 (fp322, texts 1, 3, 5, 7) against three own-text forecasts from the same draws: OLD (squares of folds, exact-state error), STORED path as it is, and what basis 1 (rotated) would cost"""
import json,numpy as np,sol322b as S
from scipy.stats import spearmanr as sp
D=S.D;I=json.load(open('../info322_nemo4b.json'));T=[1,3,5,7]
def rd(f): z=np.load(D+f'E-0194/b/{f}.jsonl.kl.npz');return dict(zip(json.loads(str(z['names'][0])),z['kl'][0].astype(float)))
F={i:{**rd(f'fp322_nemo4b_{i}a'),**rd(f'fp322_nemo4b_{i}b')} for i in T};N=[n for n in F[1] if n[0]=='s'];U=[tuple(map(int,n.split('|')[1:])) for n in N];y=np.array([[np.nanmean(F[i][n]) for i in T] for n in N])
def own(i):
    z=np.load(D+f'E-0194/b/pr322lA_{i}.jsonl.price.npz');assert str(z['rids'][0])==I['A'][i];n=8;a=np.stack([z[f'st_0_{d}'][:,:,-1] for d in range(n)]).astype(float);b=np.stack([z[f'sp_0_{d}'] for d in range(n)]).astype(float);t=a.shape[-1]*9
    return .5*(a**2).sum(-1).mean(0)/t,.5*(b.sum(-1)**2).mean(0)/t,.5*(b**2).sum(-1).mean(0)/t
P=[own(i) for i in T];old=np.array([[p[0][u] for p in P] for u in U]);new,sq=(np.array([[p[c][u][0,-1] for p in P] for u in U]) for c in(1,2));rot=np.array([[p[1][u][1,-1] for p in P] for u in U]);g=np.array([S.rates([f'pr322b_nemo4b_{i}' for i in range(4)])[2].mean(0)[u][-1] for u in U]);m=y.mean(1);q=m>=1e-6;print(q.sum(),'heads measured >= 1e-6')
out={}
for n,x in(('old price',old),('STORED path, sum then square',new),('stored path, folds squared apart',sq),('GGA',g[:,None])):
    f=x.mean(1);l=np.log2(m[q]/f[q]);out[n]=(np.mean(np.abs(l)<=1),np.median(np.abs(l)),sp(f,m)[0]);print(f'{n:34s} within [.5, 2] {100*out[n][0]:.0f} %, median |log2| {out[n][1]:.2f}, rank all {out[n][2]:.3f}, rank of the >= 1e-6 {sp(f[q],m[q])[0]:.3f}, sum measured / forecast {m[q].sum()/f[q].sum():.2f}')
a,b=out['STORED path, sum then square'],out['old price'];print('(A)','PASS' if a[0]>=.8 and a[1]<=b[1]/2 and a[2]>=.94 else 'FAIL')
for j in np.argsort(-m)[:26]: print(U[j],'measured %.3g old %.3g STORED %.3g rotated %.3g'%(m[j],old[j].mean(),new[j].mean(),rot[j].mean()),'measured / stored by text',np.round(y[j]/new[j],2).tolist())
s=[np.array([p[1] for p in P]).mean(0)[:,:,k].sum((0,1)) for k in(0,1)];print('whole state, forecast rotated / not, 8 6 4 3 2 bit',np.round(s[1]/s[0],2),'(measured, whole state .435 .349 .576 at 4 3 2)')
