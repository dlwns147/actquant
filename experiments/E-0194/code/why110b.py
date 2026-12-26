"""why110b.py (post hoc, container): prices of the step 110 plans in KL x 1000 (divided by 2 x 2,048): G, I, H and S (signed over heads too), each label draw and s apart; sum of the 2-bit heads' share"""
import sys,os,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mk103 as M,dp110 as DP
b_=lambda f:np.stack([np.asarray(q[j][0]) for q in[torch.load(f,map_location='cpu',weights_only=False)['plan']] for j in sorted(q)]).astype(int)
A=M.A;F={p:A+f'E-0194/{p}.pt' for p in('G7','I7','H7','H7g','G8','H8','H8g')};F.update({p:A+M.PL[p] for p in('HX1017','A2','DB7')});N=np.arange(768)
f=lambda x,o:x.reshape(32,2,3,768,5)[...,N,o]
for p,q in F.items():
    o=np.searchsorted(DP.W,b_(q).ravel());g,i,h=(f(DP.P[k],o).sum(-1).mean((0,1,2))/4.096 for k in 'GIH');s=f(DP.S1,o);S=(s.sum(-1)**2)/4.096;b=s[...,o==0]
    print(f'{p:7s} G {g:5.1f} I {i:5.1f} H {h:5.1f} S {S.mean():5.1f} | S by draw',S.mean((0,2)).round(1).tolist(),'by s',S.mean((0,1)).round(1).tolist(),'| 2-bit heads',int((o==0).sum()),'I %.1f H %.1f S %.1f'%(f(DP.P['I'],o)[...,o==0].sum(-1).mean()/4.096,(b**2).sum(-1).mean()/4.096,(b.sum(-1)**2).mean()/4.096))
I,H=(DP.P[k].mean((0,1,2)).reshape(768,5).sum(0)/4.096 for k in 'IH');print('all heads at one width 2 3 4 6 8: I',I.round(1).tolist(),'H',H.round(1).tolist())
