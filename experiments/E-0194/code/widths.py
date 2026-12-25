import torch,numpy as np
R='/SSD/actquant_rloop/';W={}
for n,p in(('HX','E-0183/plans/HX1017.pt'),('DB7','E-0189/plans/DB7.pt'),('A2','E-0194/A2.pt')):
    J=torch.load(R+p,weights_only=False,map_location='cpu');z=J['plan'];w=np.stack([np.asarray(z[k][0]) for k in sorted(z)]).astype(int);W[n]=w;print(n,{int(b):int((w==b).sum()) for b in np.unique(w)},w.mean(1).round(1).tolist())
print((W['HX']!=W['DB7']).sum(),(W['HX']!=W['A2']).sum(),(W['DB7']!=W['A2']).sum())
