"""loop294.py (host; step 294): the predictor loop the user asked for (fit -> search -> measure the picks -> refit), N4 .50.
 r(plan) = KL a token of a plan held still = r0 + sum over units of theta[unit, width] (0 at 8 bit / KV 4)
 prior    theta ~ N(P, ..), P = exp(a_class) * pi^b, pi = the gradient price (damage a token, sched179 / step 293), class = state 6 4 3 2, K 3 2, V 3 2; a unit's widths share a factor: Cov = P P' (t1^2 + t2^2 [same width]); noise (sr * y)^2 + s0^2. a, b, t1, t2, sr, s0 by marginal likelihood
 search   the greedy queue (least damage a freed byte when memory is full) on a posterior DRAW (Matheron), prices kept >= 2 % of P
 path     J = sum over blocks of 128 tokens of r(plan in force); on measured plans log r is interpolated between TOK
usage: loop294.py test A.npz..            r of X's plans against X's gradual run
       loop294.py draw OUT_TAG N SEED A.npz.. [pi=PRICES]    fits, writes ../plansOUT_TAG.npz: N queues (draws; queue 0 = posterior mean) at TOK + X at TOK
       loop294.py read A.npz..            measured J of every queue against X (paired over texts), predicted beside it"""
import sys,os,json,numpy as np
A_=sys.argv[1:];sys.argv=[sys.argv[0],'d'];import mk293 as M
from scipy.optimize import minimize
Z,S,W,B=M.Z,M.S,M.W,np.array(M.S.B,float);PR=300;TL=S.LIM['N4'];CAP=S.cap(.5,'N4',PR);TOK=(1748,2260,2772,3284,3796,4180,4436);S8,K4=np.full(768,8),np.full(64,4);IW={8:4,6:3,4:2,3:1,2:0}
def xtab():
    """X's prices from 8 bit / KV 4: st [768, 5] (widths 2 3 4 6 8), kv [64, 2] (to 3, to 2)"""
    s=Z.st-Z.st[:,4:5];k=np.stack([Z.kv[:,0],Z.kv.sum(1)],1);return s,k
def retaken(f):
    """X's prices down to the reached plan, the second-order prices retaken there (arm D of step 293) below it"""
    s,k=xtab();P=M.load(f);iw=np.array([IW[int(w)] for w in M.PS]);a=s[np.arange(768),iw][:,None]+P['st'][1];s=np.where(np.isfinite(a),a,s);h=np.where(M.PK<4,k[np.arange(64),np.clip(3-M.PK,0,1)],0)[:,None]+P['kv'][1];return s,np.where(np.isfinite(h),h,k)
def queue(st,kv):
    """-> {tokens written n: plan in force from n on}, end. Greedy: least (price there - price here) / freed byte"""
    s,k=np.full(768,4),np.full(64,4);p={};R=np.arange(768);fs=(B[s][:,None]-B[None])
    for n in S.grid(PR,PR+TL):
        b=n//128;kb=lambda w:4096.*(w-2)*b
        while B[s].sum()+96+S.WIN+b*S.B2+4096.*b*(k-2).sum()>CAP:
            f=B[s][:,None]-B[None];q=np.where(np.arange(5)[None]<s[:,None],(st-st[R,s][:,None])/np.maximum(f,1),np.inf);c=np.where(k<4,kv[np.arange(64),np.clip(3-k,0,1)],0);g=np.stack([np.where(k>w,(kv[:,3-w]-c)/(4096.*np.maximum(k-w,1)*b),np.inf) for w in(3,2)],1);i,j=q.argmin(),g.argmin()
            if not np.isfinite(min(q.flat[i],g.flat[j])): return p,n-1
            if q.flat[i]<=g.flat[j]: s[i//5]=i%5
            else: k[j//2]=3-j%2
        p[n]=(s.copy(),k.copy())
    return p,PR+TL
def at(p,t): n=max(x for x in p if x<=PR+t);s,k=p[n];return np.array(W)[s],k
def data(F):
    """measured plans of all files: plan rows, y a token averaged over the texts and windows ALL files of a tag share"""
    T={}
    for f in F: z=np.load(f);T.setdefault(os.path.basename(f).split('_')[1],[]).append(z)
    s,k,n,y=[],[],[],[]
    for t,zz in sorted(T.items()):
        kl=np.concatenate([z['kl'] for z in zz]);v=kl.reshape(-1,kl.shape[-1]);v=v[np.isfinite(v).all(1)]/2048;s+=list(zz[0]['s']);k+=list(zz[0]['k']);n+=[f'{t}:{x}' for x in zz[0]['names']];y+=list(v.T)
    return np.array(s),np.array(k),n,y
CL=lambda u,j:j if u<768 else 4+2*((u-768)//32)+(0 if j==0 else 1)
class Fit:
    def __init__(f,s,k,y,pi):
        st,kv=pi;f.pi=np.maximum(np.concatenate([st[:,:4],np.pad(kv,((0,0),(0,2)))]),1e-12);f.c=np.array([[CL(u,j) for j in range(4)] for u in range(832)]);f.live=np.ones((832,4),bool);f.live[768:,2:]=False
        f.j=np.concatenate([np.array([[IW[int(w)] for w in r] for r in s]),np.where(k==4,4,3-k)],1);f.y=y;f.n=len(y);x0=np.r_[np.zeros(8),0.,0.,np.log(.5),np.log(.5),np.log(.02),np.log(y.min()*.05),np.log(y.min())]      # a[8], b_st - 1, b_kv - 1, t1, t2, sr, s0, r0
        pr=np.r_[np.full(8,1.),.5,.5,1.,1.,1.,1.,1.];g=lambda x:f.nll(x)+.5*(((x-x0)/pr)**2).sum();f.x=minimize(g,x0,method='L-BFGS-B',options=dict(maxiter=60)).x;f.nll(f.x)
    def parts(f,x):
        b=np.r_[np.full(768,1+x[8]),np.full(64,1+x[9])][:,None];m=np.array([np.exp(np.log(f.pi[(f.c==c)&f.live]).mean()) for c in range(8)]);P=np.exp(x[f.c])*m[f.c]*(f.pi/m[f.c])**b*f.live;return P
    def nll(f,x):
        P=f.P=f.parts(x);A=np.pad(P,((0,0),(0,1)))[np.arange(832),f.j];t1,t2,sr,s0,r0=np.exp(x[10:15]);K=t1*t1*A@A.T
        for w in range(4): Q=A*(f.j==w);K+=t2*t2*Q@Q.T
        f.N=(sr*f.y)**2+s0**2;f.K=K+np.diag(f.N);f.mu=r0+A.sum(1);f.A=A;L=np.linalg.cholesky(f.K);e=np.linalg.solve(L,f.y-f.mu);return .5*e@e+np.log(np.diag(L)).sum()
    def add(f,a):
        """C Phi^T a -> [832, 4]"""
        t1,t2=np.exp(f.x[10:12]);U=(f.A*a[:,None]).sum(0);o=t1*t1*f.P*U[:,None]
        for w in range(4): o[:,w]+=t2*t2*f.P[:,w]*((f.A*(f.j==w))*a[:,None]).sum(0)
        return o
    def mean(f): return f.P+f.add(np.linalg.solve(f.K,f.y-f.mu))
    def draw(f,g):
        t1,t2=np.exp(f.x[10:12]);th=f.P*(1+t1*g.standard_normal((832,1))+t2*g.standard_normal((832,4)));y=np.exp(f.x[14])+np.pad(th,((0,0),(0,1)))[np.arange(832),f.j].sum(1)+np.sqrt(f.N)*g.standard_normal(f.n);return th+f.add(np.linalg.solve(f.K,f.y-y))
    def tab(f,th): t=np.maximum(th,.02*f.P);return np.pad(t[:768],((0,0),(0,1))),t[768:,:2]
    def pred(f,th,s,k): j=np.concatenate([np.array([[IW[int(w)] for w in r] for r in s]),np.where(k==4,4,3-k)],1);return np.exp(f.x[14])+np.pad(th,((0,0),(0,1)))[np.arange(832),j].sum(1)
def path(r):
    """[.., len(TOK)] -> J from TOK[0] to X's end, nats: log r between the points, 128 tokens a step"""
    t=np.arange(TOK[0],TOK[-1]+1,128);l=np.log(np.maximum(r,1e-9));return np.stack([np.exp([np.interp(x,TOK,q) for x in t]).sum()*128 for q in l.reshape(-1,len(TOK))]).reshape(r.shape[:-1])
def main():
    m=A_[0];F=[a for a in A_[1:] if a.endswith('.npz') and '=' not in a];pi=next((retaken(a[3:]) for a in A_ if a[:3]=='pi='),xtab())
    if m=='test':
        s,k,n,y=data(F);print('windows',len(y[0]))
        for a,v in zip(n,y): print(a,f'{1e3*v.mean():.2f} m nats a token, sd over windows {1e3*v.std():.2f}')
        return
    if m=='first':      # round 1: X at TOK, NF plans where every unit X's (re-taken) queue cuts between the block before and two after takes its earlier or later width at chance, ND queues of prices x lognormal(.6)
        tag,NF,ND,seed=A_[1],*map(int,A_[2:5]);g=np.random.default_rng(seed);O=[]
        def put(a,tab):
            q,e=queue(*tab);r=[at(q,t) for t in TOK];O.extend((f'{a}@{t}',*z) for t,z in zip(TOK,r));return r
        put('X',xtab());r=put('D',pi)
        for i in range(NF): j=i%7;a,b=r[max(0,j-1)],r[min(6,j+2)];w=g.random(832)<g.uniform(.2,.8);O.append((f'f{i}',np.where(w[:768],a[0],b[0]),np.where(w[768:],a[1],b[1])))
        for i in range(ND): l=lambda a:a*np.exp(.6*g.standard_normal((len(a),1))+.3*g.standard_normal(a.shape));put(f'l{i}',(l(pi[0]),l(pi[1])))
        np.savez(f'../plans{tag}.npz',names=[o[0] for o in O],s=np.array([o[1] for o in O]),k=np.array([o[2] for o in O]));print('plans',len(O),'different',len({(o[1].tobytes(),o[2].tobytes()) for o in O}));return
    s,k,n,y=data(F)
    if m=='draw':
        tag,N,seed=A_[1],int(A_[2]),int(A_[3]);f=Fit(s,k,np.array([v.mean() for v in y]),pi);print('constants',dict(zip('s2 s3 s4 s6 K3 K2 V3 V2 b_st b_kv t1 t2 sr s0 r0'.split(),np.r_[np.exp(f.x[:8]),1+f.x[8:10],np.exp(f.x[10:])].round(5).tolist())),'plans',f.n);p=f.mean();e=f.pred(p,s,k);print('fit: measured against posterior, rms relative',np.sqrt((((e-f.y)/f.y)**2).mean()).round(3));g=np.random.default_rng(seed);O=[];kx=xtab();Q=[('X',kx)]+[(f'q{i}',f.tab(p if i==0 else f.draw(g))) for i in range(N)]
        for a,(st,kv) in Q:
            q,e=queue(st,kv)
            for t in TOK:
                if PR+t<=e: s_,k_=at(q,t);O.append((f'{a}@{t}',s_,k_))
        P=f.pred(p,np.array([o[1] for o in O]),np.array([o[2] for o in O]));np.savez(f'../plans{tag}.npz',names=[o[0] for o in O],s=np.array([o[1] for o in O]),k=np.array([o[2] for o in O]),pred=P,x=f.x);J=path(P.reshape(-1,len(TOK)));print('plans',len(O),'predicted J / X:',(J[1:]/J[0]).round(3).tolist())
    if m=='read':
        I=[i for i,a in enumerate(n) if '@' in a];q={}
        for i in I: a,t=n[i].split('@');q.setdefault(a,{})[int(t)]=y[i]
        g=np.random.default_rng(0);R=[]
        for a,d in q.items():
            if a.endswith(':X') or len(d)<len(TOK): continue
            b=q[a.split(':')[0]+':X'];J=lambda d,w:path(np.array([d[t][w].mean() for t in TOK]));w0=np.arange(len(d[TOK[0]]));c=[J(d,w)/J(b,w) for w in(g.integers(0,len(w0),(400,len(w0))))];R.append((J(d,w0)/J(b,w0),*np.quantile(c,(.025,.975)),a,[round(float(d[t].mean()/b[t].mean()),2) for t in TOK]))
        for r in sorted(R): print(f'{r[3]:12s} J / X {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}] by token {dict(zip(TOK,r[4]))}')
if __name__=='__main__': main()
