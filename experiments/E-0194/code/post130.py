"""post130.py dump (container) | read (host): POST HOC after step 130: do the plans the gradient price misjudges (HX1017, A2 better than priced) keep old content better? L = mk51.py's measured loss of old content (uniform-map laws x native memory), compensated maps the same formula from U*u laws if on file"""
import sys,os,numpy as np
if sys.argv[1]=='dump':
    s=open(os.path.dirname(os.path.abspath(__file__))+'/mk51.py').read();exec(s[s.index('import numpy'):s.index("src=open(W")]);np.savez(R+'E-0194/loss51.npz',L=L,mem=mem,a=a,b=b,dm=dm)
    for f in ('U2u_lin.npz','U2_lin.npz'): print(f,os.path.exists(C+f),list(np.load(C+f).keys()) if os.path.exists(C+f) else '')
    if all(os.path.exists(C+f'U{w}u_lin.npz') for w in BW): np.savez(R+'E-0194/loss51u.npz',**{k:np.stack([np.load(C+f'U{w}u_lin.npz')[k].ravel() for w in BW],1) for k in('a','b')});print('compensated laws saved')
    sys.exit()
from scipy.stats import spearmanr
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/';z=np.load(A+'loss51.npz');bz=np.load(A+'bits130.npz');W=[2,3,4,6,8]
P=dict(HX=(7.0,.0176),A2=(12.0,.0138),E32=(14.3,.0096),W32=(18.8,.0108),W16b=(18.9,.0110),DB7=(21.8,.0218),P32=(24.1,.0218),V32=(25.0,.0238),I7=(39.4,.0381),V7=(41.8,.0246),G7=(59.3,.0353),O7=(69.3,.0389),C7=(75.9,.0451))
Ls={'raw law':z['L']}
if os.path.exists(A+'loss51u.npz'): a=np.load(A+'loss51u.npz')['a'];Ls['compensated law']=1-np.exp(np.minimum(a,0)*np.minimum(z['mem'],16384)[:,None])
S=np.log([v[0] for v in P.values()]);G=np.log([v[1] for v in P.values()]);lay=np.arange(768)//32;mem=z['mem']
for nm,L in Ls.items():
    for q,m in(('all heads',mem>0),('memory > 40 writes',mem>40),('memory > 40, layers 8-15',(mem>40)&(lay>7)&(lay<16)),('memory > 2,048',mem>2048)):
        l=np.array([L[np.arange(768),np.searchsorted(W,bz[n])][m].sum() for n in P]);rs=lambda y,x:y-np.polyval(np.polyfit(x,y,1),x)
        print(f'{nm}, {q} ({int(m.sum())} heads):',dict(zip(P,l.round(1))),'| Spearman with slip %.2f, partial given the gradient %.2f'%(spearmanr(l,S)[0],np.corrcoef(rs(S,G),rs(np.log(l+1e-3),G))[0,1]))
print('residual of log slip on log gradient',dict(zip(P,(S-np.polyval(np.polyfit(G,S,1),G)).round(2))))
