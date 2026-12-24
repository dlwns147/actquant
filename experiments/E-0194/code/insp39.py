import torch,numpy as np
R='/SSD/actquant_rloop/';P={n:torch.load(f,weights_only=False,map_location='cpu') for n,f in dict(HX=R+'E-0183/plans/HX1017.pt',DB7=R+'E-0189/plans/DB7.pt',W5S=R+'E-0190/plans/W5S.pt').items()}
def T(n): p=P[n]['plan'];return np.stack([np.asarray(p[k][0]) for k in sorted(p)]),np.stack([np.asarray(p[k][1]) for k in sorted(p)])
a,b=T('HX');print('order row',b[0,0,:20],b.dtype,'is a permutation',all(sorted(x)==list(range(128)) for x in b.reshape(-1,128)))
for n in('DB7','W5S'):
    c,d=T(n);e=(b==d).all(-1);print(n,'same order',e.sum(),'when widths equal',e[a==c].mean(),'when widths differ',e[a!=c].mean())
c=P['HX']['candidates'];print('candidates',c if len(str(c))<600 else (len(c),str(c[0])[:300]))
