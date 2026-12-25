"""mk79.py: step 79 maps t79_{HN,FQ}.npz: s = residual scale per head in layers 8-15, slow heads (memory > 40) whose width differs between HX1017 and F1; HN = HC with the noise size of F1's width there, FQ = F1u with that of HX1017's; 1 elsewhere. Container"""
import numpy as np,torch
R='/SSD/actquant_rloop/';wd=lambda f:(lambda p:np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int))(torch.load(R+f,weights_only=False,map_location='cpu')['plan'])
h,f=wd('E-0183/plans/HX1017.pt'),wd('E-0194/F1.pt');mem=np.load(R+'E-0191/out/coef/RES16.npz')['mem'];rho={2:.291,3:.098,4:.045,6:.011,8:.0028};r=np.vectorize(rho.get);l=np.arange(24)[:,None]*np.ones((1,32));m=(l>=8)&(l<16)&(mem>40);n=lambda w,s:round(float(((r(w)*s)[m]**2).sum()),2)
for x,(w,t) in dict(HN=(h,f),FQ=(f,h)).items():
    s=np.where(m,r(t)/r(w),1.).astype(np.float32);np.savez(R+f'E-0191/specs/t79_{x}.npz',s=s);print(x,'heads scaled',int((s!=1).sum()),'up',int((s>1).sum()),'down',int((s<1).sum()),'values',{round(float(v),2):int((s==v).sum()) for v in np.unique(s)},'lasting noise %.2f -> %.2f'%(n(w,1),n(w,s)))
