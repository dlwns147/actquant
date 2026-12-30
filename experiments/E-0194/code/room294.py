"""room294.py ROUNDS PRICES.npz [n]: room left over X as the fitted predictor sees it. For the posterior mean: forecast J(its queue) / J(X). For posterior draws d (each a possible truth): J_d(queue of d) / J_d(X), i.e. what knowing the prices exactly would give = ceiling of learning with this search; and J_d(mean's queue) / J_d(X) = what the present proposal is expected to give"""
import sys;A_=sys.argv[1:];sys.argv=['x','0','0'];import mk294 as K
sys.argv=['x','0'];import fit294b as F,numpy as np;L=F.L
z=np.load(A_[1]);V,I=F.load(A_[0].split(','));F.minimize=lambda *a,**k:type('r',(),dict(fun=0.,x=z['x'],nit=0));f=F.Fit(V,I,L.retaken('../prices293.npz'),[tuple(z['tau'])]);nb=f.nb;p=300;end=4180
tab=lambda t:(lambda t:(np.pad(t[:768],((0,0),(0,1))),np.maximum.accumulate(t[768:,:2],1)))(np.maximum(t,.02*f.P))
def feat(t): E,_=K.events(*t,p);return F.feats([p,end,[e for e in E if e[0]<=p+B1]],nb,f.tau)
B1=F.B0+nb*F.BL;X=feat(L.xtab());m=f.mean();M=feat(tab(m));J=lambda th,G:f.pred(th,G).sum();print('posterior mean: J(its queue) / J(X)',round(J(m,M)/J(m,X),4),'; prior mean with fitted class constants',round(J(m,feat(tab(f.P)))/J(m,X),4));g=np.random.default_rng(7);R=[]
for i in range(int(A_[2]) if len(A_)>2 else 20): d=f.draw(g);x=J(d,X);R.append((J(d,feat(tab(d)))/x,J(d,M)/x))
R=np.array(R);print('ceiling (prices known)',R[:,0].mean().round(4),np.quantile(R[:,0],(.1,.9)).round(4),'; proposal',R[:,1].mean().round(4),np.quantile(R[:,1],(.1,.9)).round(4))
