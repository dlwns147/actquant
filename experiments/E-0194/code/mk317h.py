"""mk317h.py (host): STEP 317 d: plans the PAIR queue (sched317.py: state formats (bits, slots) + KV) really reaches, held still, against G's (slots fixed at 8) at the same cap and the same token. -> plansc18.npz; run317.sh c18_16-20 .. 28-32 (texts 16 to 32: none of them priced at periods 1, 2, 4), window 3,072 to 5,120
Cells N4 .50, N8 .50, N4 .60; times: half way between the first cut and G's last held token, and G's last held token. Fourth arm P1+ = the pair queue with at least ONE slot at every head (periods 2, 4, 9), told beside: the user fixed PW in every state codec, 0 slots waits for their word (added 12-30 21:0x, before the prices were read; p156). Third arm S = G's plan with every 2-bit head of a pair that is 2 bit in BOTH heads put to 3 bit + 3 slots (one rule for all heads, no score; bytes <= G's)
FROZEN before the prices were read (12-30 21:0x):
 GO     pair / G total KL, mean over the two times: N4 .50 and N8 .50 both <= .92 with the 95 % upper end < 1, and N4 .60 not above 1.02 -> real queues in the engine
 SCORE  pair / S < 1 with the upper end < 1 at N4 .50 or N8 .50 = the choice a head adds something to the plain swap; else the gain is the swap's, and is told so
 PRICE  forecast ratio against measured ratio, told; no gate
Forecast (lead): .86 / .90 / .93; pair / S .95"""
import numpy as np,sched317 as Z,sched179 as S
z=np.load('../pair_price.npz');d,kv=z['d'],z['kv'];m=S.menu('cells_all.npz',[]);N=[];A=[];K=[];Q=[];p=400
def at(E,n):
    s=np.full((768,2),(4,3));u=np.full(64,4)
    for t,k,h,v in E:
        if t<=n:
            if k=='s': s[h]=v
            else: u[h]=v
    return s,u
def by(s,u,n): x=s[:,0]*4+s[:,1];return S.UB-768*S.B[4]+Z.PB[x[::2],x[1::2]].sum()+S.WIN+n//128*sum({4:17408,3:13312,2:9216}[int(w)] for w in u)
for k,r in(('N4',.5),('N8',.5),('N4',.6)):
    T=S.LIM[k];M=S.cap(r,k,p)-Z.CNT;G,g=Z.solve(M,p,T,d,kv,m,(3,));E,e=Z.solve(M,p,T,d,kv,m);H,h1=Z.solve(M,p,T,d,kv,m,(1,2,3));n1=(min(g,e,h1)//128)*128;n0=((G[0][0]+n1)//2//128)*128
    for t,n in(('mid',n0),('end',n1)):
        a,b=at(G,n),at(E,n);c=(a[0].copy(),a[1]);two=(c[0][:,0]==0).reshape(384,2).all(1).repeat(2);c[0][two]=(1,2);f=lambda y:(sum(d[h][tuple(y[0][h])] for h in range(768))+sum(kv[i,:4-w].sum() for i,w in enumerate(y[1])))*1e3
        for nm,y in(('G',a),('pair',b),('S',c),('P1+',at(H,n))):
            assert by(*y,n)<=M;N.append(f'{k}_{int(100*r)} {t} {n-p} {nm}');A.append(np.array(S.W)[y[0][:,0]]);Q.append(np.array(Z.PS)[y[0][:,1]]);K.append(y[1]);print(f'{N[-1]:24s} bytes under the cap {M-by(*y,n):9.0f}; forecast {f(y):7.2f} m nats a token; mean bits {A[-1].mean():.2f}, mean slots {(Q[-1]-1).mean():.2f}, KV {y[1].mean():.2f}')
np.savez('../plansc18.npz',names=np.array(N),s=np.array(A).astype(np.int8),k=np.array(K),q=np.array(Q),g=np.zeros((len(N),768),int))
