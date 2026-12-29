"""sim294.py (host): the loop of loop294.py on made-up truths = X's price x lognormal(sigma) a unit x lognormal(sigma2) a width: how much below X the best possible queue lies, and how much of it R rounds of N queues x 7 plans find"""
import sys;sys.argv=[sys.argv[0],'d'];import loop294 as L,numpy as np,time
st,kv=L.xtab();T0=np.concatenate([st[:,:4],np.pad(kv,((0,0),(0,2)))]);iw=lambda s,k:np.concatenate([np.array([[L.IW[int(w)] for w in r] for r in s]),np.where(k==4,4,3-k)],1)
for s1,s2,seed in((.5,.3,0),(1.,.5,0),(1.,.5,1),(1.5,.7,0)):
    g=np.random.default_rng(seed);tr=T0*np.exp(s1*g.standard_normal((832,1))+s2*g.standard_normal((832,4)));tr=np.maximum.accumulate(tr[:,::-1],1)[:,::-1] if 0 else tr
    F=lambda s,k:2e-3+np.pad(tr,((0,0),(0,1)))[np.arange(832),iw(s,k)].sum(1)
    def plans(tab): p,_=L.queue(*tab);a=[L.at(p,t) for t in L.TOK];return np.array([x[0] for x in a]),np.array([x[1] for x in a])
    tt=(np.pad(tr[:768],((0,0),(0,1))),tr[768:,:2]);xs=plans(L.xtab());JX=L.path(F(*xs));Jo=L.path(F(*plans(tt)));s,k=xs;y=F(s,k);o=[];t0=time.time()
    for r in range(4):
        f=L.Fit(s,k,y*(1+.015*g.standard_normal(len(y))),L.xtab());N=[plans(f.tab(f.mean() if i==0 else f.draw(g))) for i in range(12)];J=[L.path(F(*q))/JX for q in N];o.append((round(J[0],3),round(min(J),3)));s=np.concatenate([s]+[q[0] for q in N]);k=np.concatenate([k]+[q[1] for q in N]);y=F(s,k)
    print(f'price error {s1}, {s2}: best possible J / X {Jo/JX:.3f}; rounds (queue of the mean, best of 12):',o,f'{time.time()-t0:.0f} s',flush=True)
