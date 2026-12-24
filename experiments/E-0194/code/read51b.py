"""read51b.py: who are the heads that HX1017 keeps and A1 / F1 do not? By damage (Eq. 8), loss of old content, weak write (b), depth"""
import numpy as np,torch
R='/SSD/actquant_rloop/';C=R+'E-0191/out/coef/';W={w:np.load(C+f'U{w}_lin.npz') for w in(2,3,4,6,8)};mem=np.load(C+'RES16.npz')['mem'].ravel();lay=np.arange(768)//32;z=np.load(R+'work/rloop/experiments/E-0128/results/p52/calib152.npz');co={int(w):z['cost'][:,i].astype(float) for i,w in enumerate(z['widths'])}
def wd(f): p=torch.load(R+f,weights_only=False,map_location='cpu')['plan'];return np.concatenate([np.asarray(p[k][0]) for k in sorted(p)]).astype(int)
P=dict(HX=wd('E-0183/plans/HX1017.pt'),A1=wd('E-0194/A1.pt'),F1=wd('E-0194/F1.pt'),D9=wd('E-0194/D9.pt'),DB7=wd('E-0189/plans/DB7.pt'));g=lambda w,x:np.array([W[q][x].ravel()[i] for i,q in enumerate(w)]);dm=lambda w:np.array([co[q][i] for i,q in enumerate(w)]);loss=lambda w:1-np.exp(np.minimum(g(w,'a'),0)*np.minimum(mem,16384))
for n in('A1','F1','DB7'):
    d=P['HX']-P[n];print(f'== HX wider than {n}: {int((d>0).sum())} heads, narrower {int((d<0).sum())}')
    for s,m in(('wider',d>0),('narrower',d<0)): print('  ',s,'per layer',np.bincount(lay[m],minlength=24).tolist(),'bits moved per layer',[int(d[m&(lay==l)].sum()) for l in range(24)],'median memory %.0f'%np.median(mem[m]))
for l in range(24): print(l,{n:float(P[n][lay==l].mean().round(2)) for n in P},'damage',{n:float(dm(P[n])[lay==l].sum().round(2)) for n in P},'loss>40',{n:float(loss(P[n])[(lay==l)&(mem>40)].sum().round(1)) for n in P})
