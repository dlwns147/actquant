"""mk71.py: step 71 per-head maps specs/t71_C1.npz (76 heads of layers 8-15 with fewer bits in F1 than in HX1017: s 0, freed; all else 1, codec), t71_C2.npz (the other 180). Container"""
import torch,numpy as np
A='/SSD/actquant_rloop/';W=lambda f:(lambda p:np.concatenate([np.asarray(p[k][0]) for k in sorted(p)]).astype(int).reshape(24,32))(torch.load(A+f,map_location='cpu',weights_only=False)['plan'])
F,H=W('E-0194/F1.pt'),W('E-0183/plans/HX1017.pt');m=np.zeros((24,32),bool);m[8:16]=1
for n,q in(('C1',m&(F<H)),('C2',m&~(F<H))): s=np.where(q,0,1);np.savez(A+f'E-0191/specs/t71_{n}.npz',s=s);print(n,'freed',int(q.sum()),'per layer',q.sum(1)[8:16].tolist(),'F1 mean bits %.2f HX %.2f'%(F[q].mean(),H[q].mean()))
