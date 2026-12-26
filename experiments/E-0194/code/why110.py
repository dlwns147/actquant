"""why110.py (post hoc, container): where do the H plan and the I plan of step 110 differ, and what do G, I, H say about it"""
import sys,os,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mk103 as M,dp110 as DP
b_=lambda f:np.stack([np.asarray(q[j][0]) for q in[torch.load(f,map_location='cpu',weights_only=False)['plan']] for j in sorted(q)]).astype(int)
A=M.A;PL={p:b_(A+f'E-0194/{p}.pt') for p in('G7','I7','H7','H7g')};PL.update({p:b_(A+M.PL[p]) for p in('HX1017','A2','DB7')});c={k:v.mean((0,1,2)) for k,v in DP.P.items()};W=DP.W;ix={p:np.searchsorted(W,b) for p,b in PL.items()};J,H=np.indices((24,32))
print({k:v.shape for k,v in DP.P.items()})
for p,i in ix.items(): print(f'{p:7s}',{k:round(float(v[J,H,i].sum()) if v.ndim==3 else float(v[np.arange(768),i.ravel()].sum()),2) for k,v in c.items()},'widths',np.bincount(i.ravel(),minlength=5).tolist())
c={k:v.reshape(24,32,5) for k,v in c.items()};f=lambda k,p:c[k][J,H,ix[p]]
for a in('H7','H7g'):
    print('bits by layer',a,'-I7',(PL[a]-PL['I7']).sum(1).tolist());d=f('I',a)-f('I','I7');o=np.argsort(-d.ravel())[:20];print(' price I by which',a,'exceeds I7:',d.sum().round(2),'; top 20 heads carry',d.ravel()[o].sum().round(2))
    for q in o: j,h=divmod(int(q),32);print('  ',(j,h),'bits',{p:int(PL[p][j,h]) for p in PL},'I %.2f H %.3f G %.2f  | I at I7 %.3f'%(f('I',a)[j,h],f('H',a)[j,h],f('G',a)[j,h],f('I','I7')[j,h]))
