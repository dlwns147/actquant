"""mk194w2.py: step 25, = mk194w.py for D9: D9u_cmp.npz = the known compensation of weak writes, head by head from the plan whose width the head took (HX1017_u2, DB7_u1, W5S_u2; ah = 0, so forgetting stays), for C9 at unchanged widths"""
import numpy as np,torch
R='/SSD/actquant_rloop/';K=R+'work/rloop/experiments/E-0191/calls/coef/';PF={'HX1017':('E-0183/plans/HX1017.pt','HX1017_u2'),'DB7':('E-0189/plans/DB7.pt','DB7_u1'),'W5S':('E-0190/plans/W5S.pt','W5S_u2')}
wd=lambda f:(lambda p:np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int))(torch.load(R+f,weights_only=False,map_location='cpu')['plan']);w=wd('E-0194/D9.pt');s=np.zeros((24,32),bool);o={x:np.zeros((24,32)) for x in('ah','bh','ch')};z0=None
for n,(f,c) in PF.items():
    z=dict(np.load(K+c+'_cmp.npz'));z0=z0 or z;print(n,'kap',z['kap'],'tau',z['tau']);m=(wd(f)==w)&~s;s|=m;assert not z['ah'].any() and z['kap']==z0['kap'] and z['tau']==z0['tau']
    for x in o: o[x][m]=z[x][m]
assert s.all();np.savez(K+'D9u_cmp.npz',**dict(z0,**{x:v.astype(z0[x].dtype) for x,v in o.items()},plan='D9'));print({x:round(float(v.sum()),1) for x,v in o.items()})
