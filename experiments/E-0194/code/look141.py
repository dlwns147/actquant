import numpy as np
D='/SSD/actquant_rloop/E-0194/'
for f in('grp194.npz','bits132.npz','loss51.npz','band194.npz','a44_q0.npz','u2_q0.npz','b/r104_0.jsonl.r104.npz'):
    z=np.load(D+f,allow_pickle=True);print(f,{k:(z[k].shape,str(z[k].dtype)) for k in list(z)[:16]})
