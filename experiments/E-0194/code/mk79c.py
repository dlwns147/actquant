"""mk79c.py: step 79 as corrected (only DOWN-scaling: up-scaled residuals blew up in the smoke). t79_FD.npz = F1u, slow heads (memory > 40) of layers 8-15 that F1 gives fewer bits than HX1017, noise brought to HX1017's width; t79_FC.npz = control, F1u's FAST two-bit heads of layers 8-15, noise x .098 / .291. Container"""
import json,numpy as np,torch
R='/SSD/actquant_rloop/';wd=lambda f:(lambda p:np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int))(torch.load(R+f,weights_only=False,map_location='cpu')['plan'])
h,f=wd('E-0183/plans/HX1017.pt'),wd('E-0194/F1.pt');mem=np.load(R+'E-0191/out/coef/RES16.npz')['mem'];rho={2:.291,3:.098,4:.045,6:.011,8:.0028};r=np.vectorize(rho.get);b=np.zeros((24,32),bool);b[8:16]=True
for x,m,t in(('FD',b&(mem>40)&(f<h),r(h)),('FC',b&(mem<=40)&(f==2),np.full((24,32),.098))):
    s=np.where(m,t/r(f),1.).astype(np.float32);assert s.max()==1;np.savez(R+f'E-0191/specs/t79_{x}.npz',s=s);q=lambda k,g:round(float(((r(f)*k)[b&g]**2).sum()),2);print(x,'heads',int(m.sum()),'slow noise %s -> %s'%(q(1,mem>40),q(s,mem>40)),'fast noise %s -> %s'%(q(1,mem<=40),q(s,mem<=40)))
J=json.load(open(R+'E-0191/specs/t68_K1_0.json'));J['rows']=[dict(z,n_end=1200) for z in J['rows'][:6]];json.dump(J,open(R+'E-0191/specs/t79_smokec.json','w'))
