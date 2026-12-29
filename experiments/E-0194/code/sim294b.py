"""sim294b.py: which plans teach most (made-up truths, as sim294.py). Designs of 7 x 12 plans a round: D posterior draws' queues | H at X-mean's plan of a block, every unit near the front flipped one step down or left with chance 1/2 (byte not matched) | M half and half"""
import sys;mode,s1,s2,NR=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]);sys.argv=[sys.argv[0],'d'];import loop294 as L,numpy as np,time
st,kv=L.xtab();T0=np.concatenate([st[:,:4],np.pad(kv,((0,0),(0,2)))]);iw=lambda s,k:np.concatenate([np.array([[L.IW[int(w)] for w in r] for r in s]),np.where(k==4,4,3-k)],1)
g=np.random.default_rng(3);tr=T0*np.exp(s1*g.standard_normal((832,1))+s2*g.standard_normal((832,4)));F=lambda s,k:2e-3+np.pad(tr,((0,0),(0,1)))[np.arange(832),iw(s,k)].sum(1)
def plans(tab): p,_=L.queue(*tab);a=[L.at(p,t) for t in L.TOK];return np.array([x[0] for x in a]),np.array([x[1] for x in a])
def flips(q,n):
    """from the plan at block t: units the queue lowers between the block before and two blocks after take a random one of their widths there"""
    S,K=[],[]
    for i in range(n):
        t=i%7;a,b=max(0,t-1),min(6,t+1);w=g.random(832)<g.random();s=np.where(w[:768],q[0][a],q[0][b]);k=np.where(w[768:],q[1][a],q[1][b]);S.append(s);K.append(k)
    return np.array(S),np.array(K)
tt=(np.pad(tr[:768],((0,0),(0,1))),tr[768:,:2]);xs=plans(L.xtab());JX=L.path(F(*xs));Jo=L.path(F(*plans(tt)));s,k=xs;y=F(s,k);o=[];m=xs
for r in range(NR):
    if mode in 'HM': q=flips(m,84 if mode=='H' else 42);s=np.concatenate([s,q[0]]);k=np.concatenate([k,q[1]])
    if mode in 'DM' and r:
        for i in range(12 if mode=='D' else 6): q=plans(f.tab(f.draw(g)));s=np.concatenate([s,q[0]]);k=np.concatenate([k,q[1]])
    if r: s=np.concatenate([s,m[0]]);k=np.concatenate([k,m[1]])
    y=F(s,k);f=L.Fit(s,k,y*(1+.01*g.standard_normal(len(y))),L.xtab());m=plans(f.tab(f.mean()));o.append((len(y),round(float(L.path(F(*m))/JX),3)))
print(mode,s1,s2,'best possible',round(float(Jo/JX),3),'(plans, queue of the mean):',o)
