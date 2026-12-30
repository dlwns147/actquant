"""mk317c.py (host): arm C of step 317 d (review 1230-2145 D2), written before 317 d is read: the pair queue with at least one slot whose prices are G's own 8-slot prices x ONE ratio a (width, period) (sum over heads at the period / at period 9), so no head has a period price of its own. Same caps, tokens, texts (16 to 32) as mk317h.py -> plansc20.npz
FROZEN: C / P1+ total KL over both times, N4 .50 and N8 .50: if the lower end is > 1 at one and neither is below 1, the per-head period prices earn their calibration; if C is within 1.02 of P1+ at both, the method takes C (12 runs of pricing are not needed); else open"""
import numpy as np,sched317 as Z,sched179 as S
src=open('mk317h.py').read();exec(src[src.index('z=np.load'):src.index("for k,r in(('N4'")])
I,S1,ids=Z.raw();v=np.maximum(I.mean((0,1)),(S1**2).mean((0,1)));
st=np.load('../fill_price.npz')['st'];st=np.maximum(np.maximum.accumulate((st-st[:,4:])[:,::-1],1)[:,::-1],0)
v[720]=0;R=v.sum(0)/v.sum(0)[:,3:];print('ratios',{(w,P):round(float(R[i,k]),2) for i,w in enumerate(S.W) for k,P in enumerate(Z.PS)})
a8=(v/2/2048)[:,4,3][:,None,None]          # 8 bit at 8 slots: the zero; its own size sets what fewer slots cost at 8 bit
c=(st[:,:,None]+a8)*R[None];c=np.maximum(c-c[:,4:,3:],0)
for k,r in(('N4',.5),('N8',.5),('N4',.6)):
    T=S.LIM[k];M=S.cap(r,k,p)-Z.CNT;G,g=Z.solve(M,p,T,d,kv,m,(3,));E,e=Z.solve(M,p,T,d,kv,m);H,h1=Z.solve(M,p,T,d,kv,m,(1,2,3));Y,y1=Z.solve(M,p,T,c,kv,m,(1,2,3));n1=(min(g,e,h1)//128)*128;n0=((G[0][0]+n1)//2//128)*128
    names=set(np.load('../plansc18.npz')['names'].tolist())
    for t,n in(('mid',n0),('end',n1)):
        assert f'{k}_{int(100*r)} {t} {n-p} P1+' in names,'plansc18 was made by other moves';y=at(Y,n);q=at(H,n);assert by(*y,n)<=M
        N.append(f'{k}_{int(100*r)} {t} {n-p} C');A.append(np.array(S.W)[y[0][:,0]]);Q.append(np.array(Z.PS)[y[0][:,1]]);K.append(y[1]);print(N[-1],'reach',y1-p,'heads whose format differs from P1+',int((y[0]!=q[0]).any(1).sum()),'mean bits %.2f slots %.2f'%(A[-1].mean(),(Q[-1]-1).mean()))
np.savez('../plansc20.npz',names=np.array(N),s=np.array(A).astype(np.int8),k=np.array(K),q=np.array(Q),g=np.zeros((len(N),768),int))
