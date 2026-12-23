"""mklin.py PLAN...: per-head a, b, c of step 10b (sums over 16 texts) -> out/coef/PLAN_lin.npz. Heads whose regressors are not independent, or with an almost empty matrix (exiting write + decay > 50 % of |T|^2), keep the pooled fit only if inside the bounds; else clipped. HG7 22.16 = 0 (runaway head, as in step 5b)"""
import sys, numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/'
def fit(gr):
    X=gr[...,:3,:3]; y=gr[...,:3,3]; d=np.sqrt(np.maximum(np.einsum('...ii->...i',X),1e-300)); R=X/d[...,None]/d[...,None,:]; ok=np.linalg.eigvalsh(np.nan_to_num(R))[...,0]>1e-6; co=np.zeros(y.shape); co[ok]=np.linalg.solve(R[ok],(y/d)[ok][...,None])[...,0]/d[ok]; return co,ok
for p in sys.argv[1:]:
    g=np.load(D+f'rep/vsp_{p}.jsonl.gain.npz')['gram'].astype(float); co,ok=fit(g.sum(0)); h=[fit(g[i::2].sum(0))[0] for i in (0,1)]; lo,hi=np.array([-.5,-1,-1]),np.array([.02,.5,.5]); cl=np.clip(co,lo,hi); n=[int((cl[...,i]!=co[...,i]).sum()) for i in range(3)]
    if p=='HG7': cl[22,16]=0
    np.savez(D+f'coef/{p}_lin.npz',a=cl[...,0],b=cl[...,1],c=cl[...,2]); print(p,'not independent',int((~ok).sum()),'clipped a b c',n,'text halves r',[round(float(np.corrcoef(np.clip(h[0][...,i],lo[i],hi[i]).ravel(),np.clip(h[1][...,i],lo[i],hi[i]).ravel())[0,1]),3) for i in range(3)],'a pct 1 50 99 max',np.percentile(cl[...,0],(1,50,99,100)).round(4),'heads a > 0.0005:',int((cl[...,0]>5e-4).sum()))
