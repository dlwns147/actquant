import torch, numpy as np
D='/SSD/actquant_rloop/'
p={n:torch.load(D+f,map_location='cpu',weights_only=False) for n,f in dict(HX='E-0183/plans/HX1017.pt',DB='E-0189/plans/DB7.pt',WS='E-0190/plans/W5S.pt',WE='E-0190/plans/W5E.pt',HG='E-0190/plans/HG7.pt').items()}
x=p['WE']; print(type(x), list(x)[:6] if isinstance(x,dict) else '')
W=lambda o: np.stack([np.asarray(o['plan'][i][0]) for i in range(24)])
w={n:W(o) for n,o in p.items()}
g={n:np.load(D+f'E-0191/out/coef/{f}.npz') for n,f in dict(HX='HX1017',DB='DB7',WS='W5S',WE='W5E',HG='HG7').items()}
print('keys',g['WE'].files,{k:g['WE'][k].shape for k in g['WE'].files if g['WE'][k].size<1e5})
for n in w: print(n,'width counts',dict(zip(*[v.tolist() for v in np.unique(w[n],return_counts=True)])),'sum gamma/layer',np.nansum(g[n]['gamma'],1).round(3).tolist())
d=w['WE']!=w['WS']; print('changed heads',d.sum(),'by layer',d.sum(1).tolist())
for l,h in np.argwhere(d): print(f'{l}.{h} {w["WS"][l,h]}->{w["WE"][l,h]} g {g["WS"]["gamma"][l,h]:.4f}->{g["WE"]["gamma"][l,h]:.4f}',end=' | ')
print(); dg=g['WE']['gamma']-g['WS']['gamma']; print('gain change outside the changed heads: max',np.nanmax(np.abs(np.where(d,0,dg))).round(4),'sum in changed',np.nansum(dg[d]).round(3),'sum outside',np.nansum(dg[~d]).round(3))
i=np.argsort(-np.abs(np.nan_to_num(np.where(d,0,dg))).ravel())[:12]; print('largest outside',[(f'{j//32}.{j%32}',int(w['WS'].ravel()[j]),round(float(g['WS']['gamma'].ravel()[j]),4),round(float(g['WE']['gamma'].ravel()[j]),4)) for j in i])
