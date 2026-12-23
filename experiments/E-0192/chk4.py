import sys,numpy as np,torch
R='/SSD/actquant_rloop/work/rloop/experiments/E-0191/'; A='/SSD/actquant_rloop/'; sys.argv=['x']; sys.path.insert(0,R+'code'); import mkcmp
P=torch.load(A+'E-0183/plans/HX1017.pt',map_location='cpu',weights_only=False)['plan']; w=np.array([[int(x) for x in P[k][0]] for k in sorted(P)])
g=np.load(R+'calls/law_out/HX1017_ou.jsonl.gain.npz')['gram'].astype(float); m,ok=mkcmp.fit(g.sum(0)); h=[mkcmp.fit(g[i::2].sum(0))[0] for i in (0,1)]; L=np.load(A+'E-0191/out/coef/HX1017_lin.npz'); q=np.load(R+'calls/coef/HX1017_ou_cmp.npz'); u=np.load(R+'calls/coef/HX1017_u2_cmp.npz'); G=g.sum(0)
for i,j in zip(*np.where((m[...,1]>.3)&ok)): print(i,j,'bit',w[i,j],'law a b c',m[i,j].round(3),'halves b',h[0][i,j,1].round(2),h[1][i,j,1].round(2),'dep b',round(float(L['b'][i,j]),3),'gain bh',round(float(q['bh'][i,j]),2),'->',round(float(u['bh'][i,j]),2),'|D|/|M|',round((G[i,j,1,1]/G[i,j,0,0])**.5,5))
