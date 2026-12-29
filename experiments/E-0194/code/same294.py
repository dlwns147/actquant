"""same294.py: queues of step 293's prices against X's from a_mid on: state bytes freed alike at X's three-quarter point, and the forecast damage of either queue under the re-taken price"""
import sys;sys.argv=[sys.argv[0],'d'];import mk293 as M,numpy as np
B,W=M.B,M.W;A=M.arms('../prices293.npz');o,n0=M.tables(300,0,A);n1=M.Z.at('N4',.5,300,.75)[0];s0,k0=M.PS,M.PK;st,kv=A['G'];pd=A['D'];iw={w:i for i,w in enumerate(W)}
def r(s,k,t): a,b=t;return sum(a[i,iw[int(x)]] for i,x in enumerate(s) if x<s0[i])+sum(b[i,3-x] for i,x in enumerate(k) if x<k0[i])
def run(E):
    s,k=s0.copy(),k0.copy();J=[0,0,0];E=sorted(E,key=lambda e:e[0]);i=0;b={}
    for n in range(300,300+n1+129,128):
        n=(n//128)*128
        while i<len(E) and E[i][0]<=n:
            _,q,u,w=E[i];i+=1
            if q=='s': s[u]=min(s[u],w)
            else: k[u]=min(k[u],w)
        if 300+n0<=n<300+n1: J=[a+128*r(s,k,t) for a,t in zip(J,(A['X'],pd,(st,kv)))]
    return np.array(J),s,k
f=lambda s:np.array([B[iw[int(a)]]-B[iw[int(b)]] for a,b in zip(s0,s)],float)
R={a:run(o[a][0]) for a in 'XGDFW'};x=f(R['X'][1])
for a in 'XGDFW': y=f(R[a][1]);print(a,'state bytes freed alike',round(np.minimum(x,y).sum()/x.sum(),3),'KV heads alike',(R[a][2]==R['X'][2]).mean().round(2),'forecast added nats a text, a_mid to 3/4, under X / D / G prices',R[a][0].round(2))
