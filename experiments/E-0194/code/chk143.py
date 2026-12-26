import numpy as np, torch
from collections import Counter
R='/SSD/actquant_rloop/'
z=np.load(R+'E-0194/pred141b.npz',allow_pickle=True)
for k in z.files: print(k,z[k].shape,z[k].dtype,(z[k].ravel()[:4]))
G={}
for k in z.files:
    v=z[k]
    if v.dtype==bool and v.size==768: G[k]=v.ravel()
    elif v.size==256 and v.dtype.kind in 'iu': m=np.zeros(768,bool); m[v.ravel()]=1; G[k]=m
    elif v.size==768 and v.dtype.kind in 'iuUS':
        for u in np.unique(v)[:6]: G[f'{k}={u}']=v.ravel()==u
for n,f in dict(HX1017='E-0183/plans/HX1017.pt',E32='E-0194/E32.pt',DB7='E-0189/plans/DB7.pt').items():
    p=torch.load(R+f,weights_only=False,map_location='cpu')['plan'];w=np.concatenate([np.asarray(p[k][0]) for k in sorted(p)]).astype(int).ravel()
    print(n,'all',sorted(Counter(w.tolist()).items()),round(w.mean(),2))
    for g,m in G.items(): print('   ',g,m.sum(),sorted(Counter(w[m].tolist()).items()),'mean',round(w[m].mean(),2))
