"""side294c1.py: r3787 to r3790 (175 plans held still, 8 calibration texts): how far the units' late damage lies from the gradient price (t1, t2 by marginal likelihood), noise between texts, plans left out"""
import sys,glob;sys.argv=[sys.argv[0],'d'];import loop294 as L,numpy as np
F=sorted(glob.glob('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/m294_c1_*.npz'));s,k,n,y=L.data(F);y=np.array(y);print('plans, windows',y.shape)
rk=lambda x:np.argsort(np.argsort(x));c=lambda a,b:np.corrcoef(rk(a),rk(b))[0,1].round(3)
f_=[i for i,a in enumerate(n) if '@' not in a];print('mixed plans',len(f_),'half of texts against half',c(y[f_][:,::2].mean(1),y[f_][:,1::2].mean(1)))
f=L.Fit(s,k,y.mean(1),L.xtab());print(dict(zip('s2 s3 s4 s6 K3 K2 V3 V2 b_st b_kv t1 t2 sr s0 r0'.split(),np.r_[np.exp(f.x[:8]),1+f.x[8:10],np.exp(f.x[10:])].round(4).tolist())))
al=np.linalg.inv(f.K);loo=f.y-al@(f.y-f.mu)/np.diag(al)   # left-one-out, constants kept
print('left out, all plans: fit',c(loo,f.y),'prior',c(f.mu,f.y),'rms rel fit',np.sqrt(((loo/f.y-1)**2).mean()).round(3),'prior',np.sqrt(((f.mu/f.y-1)**2).mean()).round(3));print('mixed only: fit',c(loo[f_],f.y[f_]),'prior',c(f.mu[f_],f.y[f_]))
