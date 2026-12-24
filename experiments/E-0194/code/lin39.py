"""lin39.py: step 39b. E-0194/law/U{w}.jsonl.gain.npz (uniform maps, as deployed) -> out/coef/U{w}_lin.npz (bounds of mklin.py) and check: the same head at the same width inside HX1017 / DB7 / W5S has the same law?"""
import numpy as np,torch,os
R='/SSD/actquant_rloop/';C=R+'E-0191/out/coef/'
def fit(gr):
    X=gr[...,:3,:3];y=gr[...,:3,3];d=np.sqrt(np.maximum(np.einsum('...ii->...i',X),1e-300));Q=X/d[...,None]/d[...,None,:];ok=np.linalg.eigvalsh(np.nan_to_num(Q))[...,0]>1e-6;co=np.zeros(y.shape);co[ok]=np.linalg.solve(Q[ok],(y/d)[ok][...,None])[...,0]/d[ok];return co,ok
PW=dict(HX1017='E-0183/plans/HX1017.pt',DB7='E-0189/plans/DB7.pt',W5S='E-0190/plans/W5S.pt');B={n:(lambda p:np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int))(torch.load(R+f,weights_only=False,map_location='cpu')['plan']) for n,f in PW.items()};L={n:np.load(C+n+'_lin.npz') for n in PW}
for w in(2,3,4,6,8):
    f=R+f'E-0194/law/U{w}.jsonl.gain.npz'
    if not os.path.exists(f): print('U',w,'not in');continue
    g=np.load(f)['gram'].astype(float);co,ok=fit(g.sum(0));cl=np.clip(co,[-.5,-1,-1],[.02,.5,.5]);np.savez(C+f'U{w}_lin.npz',a=cl[...,0],b=cl[...,1],c=cl[...,2]);print(f'U{w}: means a b c',cl.mean((0,1)).round(4),'medians',np.median(cl,(0,1)).round(4),'dependent',int((~ok).sum()),'texts',g.shape[0])
    for n in PW:
        m=B[n]==w
        if m.sum()>4: print('   in',n,int(m.sum()),'heads:',{x:'mean %.3f / %.3f r %.2f'%(cl[...,i][m].mean(),L[n][x][m].mean(),np.corrcoef(cl[...,i][m],L[n][x][m])[0,1]) for i,x in enumerate('abc')})
