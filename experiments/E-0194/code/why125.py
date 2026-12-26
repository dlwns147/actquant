"""why125.py (host, post hoc): where W32 (slip 18.8) and HX1017 (7.0) differ, and which price on the 32 WikiText windows would pay for HX1017's widths there: G, I, S = squared signed sum of a window, conversion; cost(W32) - cost(HX1017) over the heads that HX1017 keeps wider (gain it buys) and narrower (what it gives up)"""
import numpy as np
exec(open(__file__.replace('why125','read120')).read().split("V={}")[0])
Z=[np.load(A+f'E-0191/out/f/p12{n}_own_{r}.npz') for n in(2,5) for r in('0-8','8-16')];cat=lambda k:np.concatenate([z_[k] for z_ in Z])[:,0].reshape(32,768,5,-1)
G,I,S=cat('st_G'),cat('st_I'),cat('st_S1w');P=dict(G=G.sum(-1).mean(0),I=I.sum(-1).mean(0),conv=G[...,0].mean(0),S=(S.sum(-1)**2).mean(0),Sw=(S**2).sum(-1).mean(0));w=DP.dp(P['G'],6997856);W_=DP.W;lay=a//32
db=bt('DB7') if any(os.path.exists(A+f'E-0194/b/n1{k}_DB7.jsonl.n103.npz') for k in('03','10')) else None
print('widths W32',np.bincount(w,minlength=5),'HX',np.bincount(hx,minlength=5));up,dn=hx>w,hx<w;print('HX wider',up.sum(),'narrower',dn.sum(),'| by layer block 0-7, 8-15, 16-23: wider',[int((up&(lay//8==i)).sum()) for i in range(3)],'narrower',[int((dn&(lay//8==i)).sum()) for i in range(3)])
print('moves W32 -> HX',{f'{W_[i]}>{W_[j]}':int(((w==i)&(hx==j)).sum()) for i in range(5) for j in range(5) if i!=j and ((w==i)&(hx==j)).sum()>4})
if db is not None: q17=(lay>=16)&(hx==1)&(db==0);print('the 17 of step 59 (layers 16-23, HX 3 bit, DB7 2 bit):',q17.sum(),'W32 widths there',np.bincount(w[q17],minlength=5),'I7',np.bincount(i7[q17],minlength=5))
for k,x in P.items(): g=x[a,w]-x[a,hx];o=DP.dp(x,6997856);print(f'{k:5s} cost W32 {x[a,w].sum():.3g} HX {x[a,hx].sum():.3g} own plan {x[a,o].sum():.3g} | gained by wider {g[up].sum():.3g}, lost by narrower {g[dn].sum():.3g} | own plan: same as HX {(o==hx).mean():.2f}, keeps {(o[q]>=hx[q]).sum()} of 55, {(o[q17]>=1).sum() if db is not None else 0} of 17, widths {np.bincount(o,minlength=5).tolist()}')
