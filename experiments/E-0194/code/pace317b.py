"""pace317b.py (host, CPU; p160): pace317.py with the reading left out there, damage ~ sqrt(1/(1-a^(2P))) (PACE's factor as an RMS), and what the two rules CHOOSE: end plans and reach of the queue under (law .5 | PACE rms | PACE E) prices, formats that differ, and the damage of each queue in the MEASURED head prices (pair_price.npz, Q's own) up to Q's reach, .50, N4 and N8, median prompt"""
import numpy as np,sched317 as Z,sched179 as S,mk317e as X
I,S1,ids=Z.raw();hl=np.load('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/feat217.npz')['half'];PS=np.array(Z.PS,float);v=np.maximum(I.mean((0,1)),(S1**2).mean((0,1)))/2/2048;g=np.arange(768)!=720
E=1/-np.expm1(2*PS[None]*np.log(.5)/hl[:,None]);F={'law':np.repeat(np.sqrt(9/PS)[None],768,0),'rms':np.sqrt(E/E[:,3:]),'E':E/E[:,3:]}
for k,f in F.items(): print(k,'%.3f'%np.mean([np.average(abs(np.log(v[g,w,j]/(v[g,w,3]*f[g,j]))),weights=v[g,w,3]) for w in range(4) for j in(1,2)]))
O=X.Orders('../pair_price.npz',True);a8=v[:,4,3];b=np.load('../pair_price.npz')['d'][:,:,3]+a8[:,None];p=165
def cost(f): c=b[:,:,None]*f[:,None,:];return np.maximum(c-c[:,4:,3:],0)
def path(ev,p,e):
    """damage in measured prices, summed over tokens p..e (state x tokens held; KV x tokens held)"""
    s=k=0.;cur=[(4,3)]*768
    for n,t,i,w in ev:
        if n>e: continue
        if t=='s': s+=(O.d[i][w]-O.d[i][cur[i]])*(e-n);cur[i]=w
        else: k+=O.kv[i,3-w]*(e-n)
    return s,k,cur
for c in('N4','N8'):
    M=S.cap(.5,c,p)-X.CNT;T=S.LIM[c];R={'Q':O.new(M,p,T)};[R.__setitem__(k,O.solve(k,M,p,T,cost(f),O.kv,(1,2,3))) for k,f in F.items()];e=min(x[1] for x in R.values());A={k:path(x[0],p,e) for k,x in R.items()};q=sum(A['Q'][:2])
    for k,(s,kv,cur) in A.items(): print(c,k,'reach',R[k][1]-p,'state %.3f KV %.3f, total against Q %.3f'%(s,kv,(s+kv)/q),'heads with another end format than law',sum(x!=y for x,y in zip(cur,A['law'][2])),'mean slots at the end %.2f'%np.mean([Z.PS[x[1]]-1 for x in cur]))
