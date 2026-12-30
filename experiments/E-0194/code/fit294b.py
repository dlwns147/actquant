"""fit294.py ROUND[,ROUND..] [propose OUT.npz SEED LO HI] (step 294): the predictor on REAL gradual queues. Data: KL a block of 256 tokens of every queue replayed on calibration texts (mk294.py), summed over the texts it ran on, over X's sum on the same texts. Model: KL of a block = r0 + sum over units of theta[unit, width] eased in with the age of the cut, g(age) = 1 - exp(-age / tau), tau one for the state, one for the KV; theta ~ prior round the gradient price (loop294.py). Read: measured J / X of every queue, paired over texts; how well the fit foretells queues it has not seen (leave-one-queue-out); propose: the queue of the mean and draws, each cut's price x the ease-in integral over the tokens still to come"""
import sys,json,os,glob;A_=sys.argv[1:];sys.argv=[sys.argv[0],'d'];import loop294 as L,numpy as np
from scipy.optimize import minimize
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/q179c50V_h285_';BL=256;B0=1536;IW=L.IW;CLS=np.array([[L.CL(u,j) for j in range(4)] for u in range(832)]);LIVE=np.ones((832,4),bool);LIVE[768:,2:]=False
def load(tags):
    V={};I={}
    for t in tags:
        inf=json.load(open(f'../info294_{t}.json'))
        for f in sorted(glob.glob(D+t+'_*.jsonl.sx.npz')):
            if '_pk' in f: continue
            z=np.load(f)
            for n in z.files:
                if '_294' in n: g,a=n[:-2].split('_294');V.setdefault(a if a in'XNR' else f'{t}:{a}',{})[g]=z[n][:,2].astype(float);I[a if a in'XNR' else f'{t}:{a}',g]=inf[n]
    return V,I
def feats(info,nb,tau):
    """[nb, 832, 4] aged share of every (unit, width)"""
    p,end,E=info;F=np.zeros((nb,832,4),np.float32);x=B0+BL*np.arange(nb)[:,None]+np.arange(64,BL,128)[None]
    for u,s in seq(E).items():
        ta=tau[0] if u<768 else tau[1];g=[np.where(x>=n-p,1-np.exp(-np.maximum(x-(n-p),0)/ta),0).mean(1) for n,_ in s]+[np.zeros(nb)]
        for i,(n,j) in enumerate(s): F[:,u,j]+=g[i]-g[i+1]
    return F
def seq(E):
    o={}
    for n,q,u,w in sorted(E,key=lambda e:e[0]): o.setdefault(u if q=='s' else 768+u,[]).append((n,IW[w] if q=='s' else 3-w))
    return o
class Fit:
    def __init__(f,V,I,pi,taus,skip=None,x0=None):
        Q=[a for a in V if a!='R' and a!=skip];nb=min(len(v) for a in Q for v in V[a].values());nb=(nb-B0)//BL;f.nb=nb;f.Q=Q;f.pi=np.maximum(np.concatenate([pi[0][:,:4],np.pad(pi[1],((0,0),(0,2)))]),1e-12);f.m=np.array([np.exp(np.log(f.pi[(CLS==c)&LIVE]).mean()) for c in range(8)])
        blk=lambda v:v[B0:B0+nb*BL].reshape(nb,BL).sum(1);f.y=np.concatenate([np.mean([blk(v) for v in V[a].values()],0)*(np.mean([blk(v).sum() for v in V['X'].values()])/np.mean([blk(V['X'][g]).sum() for g in V[a]])) for a in Q])/BL
        best=None
        for tau in taus:
            f.F=np.concatenate([np.mean([feats(I[a,g],nb,tau) for g in V[a]],0) for a in Q]);f.gram();r=f.opt(x0)
            if best is None or r.fun<best[0]: best=(r.fun,tau,f.F,r.x);print('tau',tau,'objective',round(r.fun,2),r.nit,flush=True)
        _,f.tau,f.F,f.x=best;f.gram();f.nll(f.x);f.al=np.linalg.solve(f.K,f.y-f.mu)
    def opt(f,x0):
        z=np.r_[np.zeros(10),np.log(.5),np.log(.3),np.log(.03),np.log(3e-4),np.log(1e-3)];pr=np.r_[np.full(8,1.),.4,.4,.7,.7,1.,1.,1.];return minimize(lambda x:f.nll(x)+.5*(((x-z)/pr)**2).sum(),z if x0 is None else x0,method='L-BFGS-B',options=dict(maxiter=60))
    def gram(f):
        Q=f.F*(f.pi*LIVE);f.Ac=[(Q*(CLS==c)).sum(2) for c in range(8)];w=[(c,(Q*(CLS==c))[:,:,j]) for c in range(8) for j in range(4) if ((CLS==c)&LIVE)[:,j].any()];f.G1={(a,b):f.Ac[a]@f.Ac[b].T for a in range(8) for b in range(8) if (a<4)==(b<4) and (a<4 or (a-4)//2==(b-4)//2)};f.G2=[(c,z@z.T) for c,z in w];f.S=np.stack([a.sum(1) for a in f.Ac])
    def nll(f,x):
        x=x.copy();x[8:10]=0;f.P=np.exp(x[CLS])*f.pi*LIVE;t1,t2,sr,s0,r0=np.exp(x[10:15]);e_=np.exp(x[:8]);K=sum(t1*t1*e_[a]*e_[b]*g for (a,b),g in f.G1.items())+sum(t2*t2*e_[c]**2*g for c,g in f.G2)
        f.mu=r0+e_@f.S;f.N=(sr*f.y)**2+s0**2;f.K=K+np.diag(f.N);C=np.linalg.cholesky(f.K);e=np.linalg.solve(C,f.y-f.mu);f.xc=x;return .5*e@e+np.log(np.diag(C)).sum()
    def add(f,a): t1,t2=np.exp(f.x[10:12]);U=np.einsum('n,nuw->uw',a,f.F)*f.P;return f.P*(t1*t1*U.sum(1,keepdims=True)+t2*t2*U)
    def mean(f): return f.P+f.add(f.al)
    def draw(f,g):
        t1,t2=np.exp(f.x[10:12]);th=f.P*(1+t1*g.standard_normal((832,1))+t2*g.standard_normal((832,4)));y=np.exp(f.x[14])+np.einsum('nuw,uw->n',f.F,th)+np.sqrt(f.N)*g.standard_normal(len(f.y));return th+f.add(np.linalg.solve(f.K,f.y-y))
    def pred(f,th,F): return np.exp(f.x[14])+np.einsum('nuw,uw->n',F,th)
def J(V,a,b='X',n=4000):
    G=sorted(set(V[a])&set(V[b]));s=lambda c:np.array([V[c][g][B0:].sum() for g in G]);u,v=s(a),s(b);i=np.random.default_rng(0).integers(0,len(G),(n,len(G)));q=u[i].sum(1)/v[i].sum(1);return u.sum()/v.sum(),*np.quantile(q,(.025,.975)),len(G)
if __name__=='__main__':
    V,I=load(A_[0].split(','));R=sorted((J(V,a),a) for a in V if a!='R')
    for (r,l,h,n),a in R: print(f'{a:10s} J / X {r:.3f} [{l:.3f}, {h:.3f}] {n} texts')
    pi=L.retaken('../prices293.npz');f=Fit(V,I,pi,[(a,b) for a in(75,150,300,600) for b in(30,100,300)]);print('tau state, KV',f.tau,dict(zip('s2 s3 s4 s6 K3 K2 V3 V2 b_st b_kv t1 t2 sr s0 r0'.split(),np.r_[np.exp(f.x[:8]),1+f.x[8:10],np.exp(f.x[10:])].round(4).tolist())),flush=True)
    th=f.mean();nb=f.nb;jq=lambda y:y.reshape(-1,nb).sum(1);p0=f.pred(f.P,f.F);k=f.Q.index('X');m=jq(f.y);c=[]
    for i,a in enumerate(f.Q):      # leave one queue out, constants kept
        keep=np.repeat(np.arange(len(f.Q))!=i,nb);K=f.K[np.ix_(keep,keep)];al=np.linalg.solve(K,(f.y-f.mu)[keep]);full=np.zeros(len(f.y));full[keep]=al;c.append(f.pred(f.P+f.add(full),f.F[i*nb:(i+1)*nb]).sum())
    c=np.array(c);rk=lambda x:np.argsort(np.argsort(x));o=[i for i in range(len(f.Q)) if i!=k];print('left-out queues: J foretold / measured, rank correlation',np.corrcoef(rk(c[o]),rk(m[o]))[0,1].round(3),'gradient prior alone',np.corrcoef(rk(jq(p0)[o]),rk(m[o]))[0,1].round(3),'rms of log ratio',np.sqrt((np.log(c/m)[o]**2).mean()).round(3))
    if 'propose' in A_:
        out,seed,lo,hi=A_[2],*map(int,A_[3:6]);g=np.random.default_rng(seed);tab=lambda t:(lambda t:(np.pad(t[:768],((0,0),(0,1))),np.maximum.accumulate(t[768:,:2],1)))(np.maximum(t,.02*f.P));Q=[('X',L.xtab(),-1),('b',tab(th),-1)]+[(f'd{h}{i}',tab(f.draw(g)),h) for h in(0,1) for i in range(22)];np.savez(out,names=[q[0] for q in Q],st=np.array([q[1][0] for q in Q]),kv=np.array([q[1][1] for q in Q]),sets=[q[2] for q in Q],lo=lo,hi=hi,x=f.x,tau=f.tau);print('written',out,len(Q))
