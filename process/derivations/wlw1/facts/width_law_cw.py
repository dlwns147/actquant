import numpy as np
z=np.load('E-0157/results/data/cw_head.npz'); cw=z['cw'];w=z['widths'];print(w)
def sl(c,name):
    for i in range(4):
        a,b=w[i],w[i+1]; r=np.log(c[:,:,i]/c[:,:,i+1])/(b-a); r=r[np.isfinite(r)]
        print(name,a,'->',b,'drop per bit quartiles',np.round(np.percentile(r,[25,50,75]),2))
sl(cw.astype(float),'C_w')
for f in ('E-0128/results/calib152.npz','E-0128/results/p52/calib152.npz'):
    try:
        q=np.load(f,allow_pickle=True);print(f,{k:q[k].shape for k in q.files});break
    except Exception as e: print(f,type(e).__name__)
