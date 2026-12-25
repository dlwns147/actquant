"""dp110.py: state plans from three additive prices of price103 (two label draws, 32 texts, s 2,048 / 4,096 / 6,144): G, I, H = (signed sum over all writes)^2 per head. Exact integer program (knapsack, 256 B grid) at a state budget. host, numpy.
Prints for each budget: widths, agreement, and a split-half check (plan from 16 texts, priced by H and by S on the other 16)."""
import numpy as np,sys
import os
R=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0191/out/f'));W=np.array([2,3,4,6,8]);HB=np.array([b*2048+256+(1024 if b==2 else 256) for b in W]);FIX=8*264*768+96
Z=[[np.load(R+f'E-0191/out/f/p103_KIVI_s{s}_{p}.npz') for p in('0-8','8-16','16-24','24-32')] for s in(0,1)];L=lambda k:np.stack([np.concatenate([z[k] for z in y]) for y in Z],1)
S1=L('st_S1');P=dict(G=L('st_G').sum(-1),I=L('st_I').sum(-1),H=S1**2)
bits=lambda p:np.load(R+f'E-0194/b/n103_{p}.jsonl.n103.npz')['bits']
def dp(c,B):
    c=c.reshape(768,5);u=(HB//256).astype(int);m=u.min();cap=(B-FIX)//256-768*m;f=np.full(cap+1,np.inf);f[0]=0;T=np.zeros((768,cap+1),np.int8)
    for h in range(768):
        n=np.full((5,cap+1),np.inf)
        for w in range(5): k=u[w]-m;n[w,k:]=f[:cap+1-k]+c[h,w]
        T[h]=n.argmin(0);f=n.min(0)
    j=int(np.argmin(f));o=np.zeros(768,int)
    for h in range(767,-1,-1): o[h]=T[h,j];j-=u[o[h]]-m
    return o
size=lambda o:int(HB[o].sum()+FIX);val=lambda c,o:c.reshape(768,5)[np.arange(768),o].sum()
def S(o,t): x=S1[t].reshape(len(t),2,3,768,5)[...,np.arange(768),o];return (x.sum(-1)**2).mean()
if __name__=='__main__':
    al=np.arange(32);Q=np.stack([bits(p) for p in('HX1017','A2','DB7')]).min(0).ravel()>=6;g=np.random.default_rng(0)
    for B in(6997856,8544352):
        print('## budget',B);O={k:dp(P[k][al].mean((0,1,2)),B) for k in P}
        if B<7e6: O.update({p:np.searchsorted(W,bits(p).ravel()) for p in('HX1017','A2','DB7')})
        else: O['U4S']=np.searchsorted(W,bits('U4S').ravel())
        for k,o in O.items(): print(f'{k:7s} bytes {size(o)} widths {np.bincount(o,minlength=5).tolist()} of the 58: below 6 bit {(o[Q]<3).sum()}, at 4 or less {(o[Q]<3).sum()} | prices x1e3: '+' '.join(f'{m} {val(P[m].mean((0,1,2)),o)/4.096:.2f}' for m in P)+f' S {S(o,al)/4.096:.2f} | same width as H {100*(o==O["H"]).mean():.0f} %')
        r={k:[] for k in P}
        for _ in range(12):
            q=g.permutation(32);a,b=q[:16],q[16:]
            for x,y in((a,b),(b,a)):
                for k in P: o=dp(P[k][x].mean((0,1,2)),B);r[k].append((val(P['H'][y].mean((0,1,2)),o)/4.096,S(o,y)/4.096))
        print('  held-out half: '+' | '.join('%s plan: H %.2f S %.2f'%(k,*np.mean(r[k],0)) for k in P))
