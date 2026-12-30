"""mk317c2.py (host): partner p157 on step 317 d, written 12-30 22:1x before any output of 317 d is read. Same cells, caps, tokens and texts (16 to 32) as mk317h.py -> plansc21.npz
 C2  arm C with MATCHED information: base = the 8-slot prices of the SAME 16 texts as P1+ (pair_price.npz d[:, :, 3]), not fill_price.npz (all 32 texts, the 16 judging ones among them). Ratios unchanged (they too come from all pricing runs: that whole-state measurements give them back is owed before a saving is claimed)
 S2  the GRADUAL plain swap: the whole queue solved again with 3 bit + 3 slots in the place of 2 bit + 8 slots (mk317e.py swap), not G's plan with its 2-bit pairs exchanged
FROZEN: C2, not C, decides the efficiency question by the rule of mk317c.py (C / P1+ at N4 .50 and N8 .50: TAKE at <= 1.02 both; HEAD PRICES EARN IT if a lower end > 1 and neither below 1; else OPEN). C is told beside.
 SEARCH  P1+ / S2 upper end < 1 at N4 .50 or N8 .50 = the free choice of format a head adds to the plain swap searched the same way; S2 / P1+ <= 1.02 at both = the plain swap goes forward, being simpler. SCORE of mk317h.py (against held S) is told but credits nothing without SEARCH"""
import numpy as np,sched317 as Z,sched179 as S
src=open('mk317h.py').read();exec(src[src.index('z=np.load'):src.index("for k,r in(('N4'")])
I,S1,ids=Z.raw();v=np.maximum(I.mean((0,1)),(S1**2).mean((0,1)));a8=(v/2/2048)[:,4,3][:,None,None]
v[720]=0;R=v.sum(0)/v.sum(0)[:,3:];c=(d[:,:,3][:,:,None]+a8)*R[None];c=np.maximum(c-c[:,4:,3:],0)
old=dict(zip(np.load('../plansc20.npz')['names'].tolist(),np.load('../plansc20.npz')['s']));names=set(np.load('../plansc18.npz')['names'].tolist())
for k,r in(('N4',.5),('N8',.5),('N4',.6)):
    T=S.LIM[k];M=S.cap(r,k,p)-Z.CNT;G,g=Z.solve(M,p,T,d,kv,m,(3,));E,e=Z.solve(M,p,T,d,kv,m);H,h1=Z.solve(M,p,T,d,kv,m,(1,2,3));Y,y1=Z.solve(M,p,T,c,kv,m,(1,2,3))
    Z.SWAP=Z.SWAPS;X,x1=Z.solve(M,p,T,d,kv,m,(2,3));Z.SWAP=None;n1=(min(g,e,h1)//128)*128;n0=((G[0][0]+n1)//2//128)*128;print(k,r,'reach G P1+ C2 S2',g-p,h1-p,y1-p,x1-p);assert min(y1,x1)>=n1
    for t,n in(('mid',n0),('end',n1)):
        assert f'{k}_{int(100*r)} {t} {n-p} P1+' in names;q=at(H,n)
        for nm,y in(('C2',at(Y,n)),('S2',at(X,n))):
            assert by(*y,n)<=M and (nm=='C2' or not ((y[0][:,0]==0).any()));N.append(f'{k}_{int(100*r)} {t} {n-p} {nm}');A.append(np.array(S.W)[y[0][:,0]]);Q.append(np.array(Z.PS)[y[0][:,1]]);K.append(y[1]);print(' ',N[-1],'heads whose format differs from P1+',int((y[0]!=q[0]).any(1).sum()),'mean bits %.2f slots %.2f'%(A[-1].mean(),(Q[-1]-1).mean()),'| widths differ from C' if nm=='C2' else '',int((A[-1]!=old[N[-1][:-1]]).sum()) if nm=='C2' else '')
np.savez('../plansc21.npz',names=np.array(N),s=np.array(A).astype(np.int8),k=np.array(K),q=np.array(Q),g=np.zeros((len(N),768),int))
