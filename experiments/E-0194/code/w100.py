import torch,numpy as np
A='/SSD/actquant_rloop/'
def wd(f): p=torch.load(A+f,weights_only=False,map_location='cpu')['plan'];return np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int)
P={n:wd(f) for n,f in dict(S59='E-0194/S59b.pt',G59='E-0194/G59b.pt',A2='E-0194/A2.pt',DB7='E-0189/plans/DB7.pt',HX='E-0183/plans/HX1017.pt').items()}
for n,w in P.items(): print(n,'heads above 2 bit by layer',[int((w[l]>2).sum()) for l in range(24)],'layer 0',sorted(w[0].tolist())[-8:])
s,g=P['S59']>2,P['G59']>2;print('above 2 bit: S',s.sum(),'G',g.sum(),'both',(s&g).sum())
