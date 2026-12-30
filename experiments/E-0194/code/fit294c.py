"""fit294c.py ROUNDS [cv] [propose OUT.npz SEED LO HI]  (step 294, after partner p143): fit294b.py with (1) blocks of 512 tokens to the LAST token (the last one partial, with its own exposure), (2) one row a queue AND panel of texts (even / odd), scaled by X's KL on the same texts, (3) cv: queues in 6 folds, constants and ages refitted without the fold; ages against no ages (tau 1e-3); order judged inside a panel, among all queues and among those within 15 % of X; propose: 400 queues (posterior draws, the mean, class constants shifted) ranked by the mean forecast"""
import sys;A_=sys.argv[1:];sys.argv=['x','0'];import fit294b as F,numpy as np;L=F.L;B0=F.B0
AGE=[(150,30),(300,30),(600,30),(1200,30),(300,150),(600,150),(1200,150),(600,600),(1200,600)];NO=[(1e-3,1e-3)];ed=None
def grid(n): return np.r_[np.arange(B0,n-200,512),n]
def sq(info,tau):
    p,end,E=info;nb=len(ed)-1;O=np.zeros((nb,832,4),np.float32);x=np.arange(B0+16,ed[-1],32);b=np.searchsorted(ed,x,'right')-1;c=np.bincount(b,minlength=nb);A={}
    def g(n,t):
        if (n,t) not in A: A[n,t]=np.bincount(b,np.where(x>=n-p,1-np.exp(-np.maximum(x-(n-p),0)/t),0),nb)/c
        return A[n,t]
    for u,s in F.seq(E).items():
        t=tau[0] if u<768 else tau[1]
        for i,(n,j) in enumerate(s): O[:,u,j]+=g(n,t)-(g(s[i+1][0],t) if i+1<len(s) else 0)
    return O
class Fit(F.Fit):
    def __init__(f,V,I,pi,taus,keep=None,x0=None,cache=None):
        ev=lambda g:G.index(g)%2;G=list(V['X']);f.R=[(a,h) for a in V if a!='R' for h in(0,1) if any(ev(g)==h for g in V[a])];f.nb=len(ed)-1;blk=lambda v:np.add.reduceat(v[:ed[-1]],ed[:-1]);w=np.diff(ed)
        XA=np.mean([blk(v).sum() for v in V['X'].values()]);Y=[]
        for a,h in f.R: g=[q for q in V[a] if ev(q)==h];Y.append(np.mean([blk(V[a][q]) for q in g],0)*XA/np.mean([blk(V['X'][q]).sum() for q in g])/w)
        f.w=w;f.full=np.array(Y);f.pi=np.maximum(np.concatenate([pi[0][:,:4],np.pad(pi[1],((0,0),(0,2)))]),1e-12);f.keep=np.array([keep is None or a in keep for a,h in f.R]);f.y=f.full[f.keep].ravel();best=None
        for t in taus:
            if t not in cache: cache[t]=np.array([np.mean([sq(I[a,q],t) for q in V[a] if ev(q)==h],0) for a,h in f.R])
            f.F=cache[t][f.keep].reshape(-1,832,4);f.gram();r=f.opt(x0)
            if best is None or r.fun<best[0]: best=(r.fun,t,r.x)
            if keep is None: print('tau',t,'objective',round(r.fun,2),flush=True)
        _,f.tau,f.x=best;f.all=cache[f.tau];f.F=f.all[f.keep].reshape(-1,832,4);f.gram();f.nll(f.x);f.al=np.linalg.solve(f.K,f.y-f.mu)
    def J(f,th,X): return (f.pred(th,X.reshape(-1,832,4)).reshape(-1,f.nb)*f.w).sum(1)
rk=lambda x:np.argsort(np.argsort(x))
def score(R,m,c,tx):
    o=[]
    for near in(9,.15):
        q=[]
        for h in(0,1):
            i=[k for k,(a,b) in enumerate(R) if b==h and a!='X'];x=R.index(('X',h));i=[k for k in i if m[k]/m[x]-1<near];q.append(np.corrcoef(rk(c[i]),rk(m[i]))[0,1]);n=len(i)
        o.append('%.3f / %.3f (%d)'%(*q,n))
    pick=[]
    for h in(0,1): i=[k for k,(a,b) in enumerate(R) if b==h];x=R.index(('X',h));k=min(i,key=lambda k:c[k]);pick.append(f'{R[k][0]} {m[k]/m[x]:.3f}')
    d=np.log(c/m);print(f'{tx:28s} order even / odd: all',o[0],'| near X',o[1],'| rms log',(d-d.mean()).std().round(4),'| would pick',pick,flush=True)
if __name__=='__main__':
    V,I=F.load(A_[0].split(','));n=min(len(v) for a in V if a!='R' for v in V[a].values());ed=grid(n);print('blocks',ed);pi=L.retaken('../prices293.npz');C={};f=Fit(V,I,pi,NO+AGE,cache=C);m=(f.full*f.w).sum(1)
    print('chosen',f.tau,dict(zip('s2 s3 s4 s6 K3 K2 V3 V2 - - t1 t2 sr s0 r0'.split(),np.exp(f.x).round(4).tolist())),flush=True)
    if 'cv' in A_:
        N=[a for a in V if a not in 'RX'];g=np.random.default_rng(1);p=g.permutation(len(N))
        for tx,T in(('ages',AGE[1:7:1]),('no ages',NO)):
            c=np.zeros(len(f.R));c0=c.copy()
            for k in range(6):
                out={N[i] for i in p[k::6]};h=Fit(V,I,pi,T,keep=[a for a in V if a not in out],x0=f.x,cache=C);j=[i for i,(a,b) in enumerate(f.R) if a in out];c[j]=h.J(h.mean(),h.all[j]);c0[j]=h.J(h.P,h.all[j])
                if k==0: x=[i for i,(a,b) in enumerate(f.R) if a=='X'];c[x]=h.J(h.mean(),h.all[x]);c0[x]=h.J(h.P,h.all[x])
            score(f.R,m,c,tx+', fitted units');score(f.R,m,c0,tx+', class constants only')
        # the gradient price alone, one scale
        f.x[:8]=0;f.nll(f.x)
        for t in((1e-3,1e-3),f.tau): score(f.R,m,f.J(f.P,C[t]),f'gradient price alone {t}')
