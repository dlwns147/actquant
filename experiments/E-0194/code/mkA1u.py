"""mkA1u.py: step 51b: compensation constants of A1 put together per head from the second-pass constants of the uniform maps (U{w}u_cmp.npz, measured at that width); no fit on A1, no accuracy"""
import numpy as np,torch
C='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';O=C+'E-0191/out/coef/';p=torch.load(C+'E-0194/A1.pt',weights_only=False,map_location='cpu')['plan'];w=np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int);U={q:np.load(O+f'U{q}u_cmp.npz') for q in(2,3,4,6,8)};F=np.load(O+'F1u_cmp.npz');print({k:(str(F[k]) if F[k].shape==() else F[k].shape) for k in F.files});print({q:(str(U[q]['plan']),float(U[q]['kap']),float(U[q]['tau'])) for q in U})
fp=torch.load(C+'E-0194/F1.pt',weights_only=False,map_location='cpu')['plan'];fw=np.stack([np.asarray(fp[k][0]) for k in sorted(fp)]).astype(int);o={}
for x in('ah','bh','ch'):
    f=lambda W:sum(np.where(W==q,U[q][x],0) for q in U);a=f(fw).ravel();b=F[x].ravel();print(x,'check on F1: composed against its own fitted constants r %.3f, medians %.3f %.3f'%(np.corrcoef(a,b)[0,1],np.median(a),np.median(b)));o[x]=f(w).astype(np.float32)
np.savez(O+'A1u_cmp.npz',**o,kap=F['kap'],tau=F['tau'],plan='A1');print('A1u: heads with a correction',int(((o['ah']!=0)|(o['bh']!=0)).sum()))
