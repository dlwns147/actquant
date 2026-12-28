"""age198.py (host, no GPU): step 198 (partner p99): ramp196.py with the CURRENT width priced at the actual age of its last cut (mode curve), in place of its fully developed rate. Rest as step 196. The queue of arm X (.50) with the state priced by its CURVE after a cut, against today's constant rate.
curve  d(h, w, tau): p164h S1r (read windows 0-64, 64-256, 256-1,024, 1,024-2,048 after the switch), squared / 2 / tokens, constant past 2,048 at the last window's height; monotone in width at each window as sched179.prices. One ramp a width (sum over heads) x the head's own rate, or per head ('head')
cost of a cut j > i with R tokens left = C_i(R) - (rate reached by j) R  (>= 0); KV = rate x R. R = tokens to the end of the arm's reach (known: capacity is deterministic)
judge  both queues are charged on the OTHER half of the texts with the curve (each head's tau from its last cut); halves both ways, 5 splits"""
import sys,os,numpy as np;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import sched179 as S
from verify179 import grid
z=[np.load(S.O+f'p164h_s0_{p}.npz') for p in S.P4.PARTS];TW=np.array([64,192,768,1024.]);ED=np.array([0,64,256,1024,2048]);r=np.concatenate([a['st_S1r'] for a in z]).astype(float).reshape(32,3,768,5,4)**2/2/TW
x,_=S.load(S.O+'p179h_k1');m=S.menu(os.path.dirname(os.path.abspath(__file__))+'/cells_all.npz',());B=S.B
def ramp(t):
    a=r[t].mean((0,1));a=a-a[:,4:5];f=np.maximum(a.sum(0),0);f=f/((f*TW).sum(1,keepdims=True)/2048+1e-300);f[4]=1;return f      # width x window, mean 1 over 2,048 tokens
def cum(f,R):      # integral of one curve (mean 1 on 0..2,048) up to R
    return sum(f[k]*np.clip(R-ED[k],0,ED[k+1]-ED[k]) for k in range(4))+f[3]*max(R-2048,0)
def hull(c,ok,i):
    a=[j for j in range(i) if ok[j]]
    if not a: return None
    q=[(c[j]-c[i])/(B[i]-B[j]) for j in a];k=int(np.argmin(q));return q[k],a[k]
def queue(M,p,T,st,kv,f,mode):
    S_=float(S.UB);w=np.full(768,4);at=np.full(768,-10**6);D=kv.T.ravel();cut=np.zeros(128,bool);E=[];end=T0=p+T;B4,SV=S.B4,S.SV
    if mode=='curve': end=queue(M,p,T,st,kv,f,'rate')[1]
    for n in grid(p,p+T):
        b=n//128;R=max(end-n,1);C=None
        while S_+S.WIN+b*(B4-(SV*cut).sum())>M:
            if C is None:
                g=np.array([cum(f[i],R)/R for i in range(5)]) if mode=='curve' else np.ones(5);sat=np.array([f[i][3] for i in range(5)]) if mode=='curve' else np.ones(5);y=[None]*768;C=1
                def upd(i):
                    j=w[i];c=st[i]*g;c=np.maximum(c,0);c[j]=st[i,j]*(cum(f[j],n-at[i]+R)-cum(f[j],n-at[i]))/R if mode=='curve' else c[j];o=hull(np.maximum(c,c[j]),m[i],j);y[i]=o if o else (np.inf,-1)
                for i in range(768): upd(i)
            a=~cut;a[64:]&=cut[:64];xx=np.where(a,D/(SV*b),np.inf) if b else np.full(128,np.inf);j=int(xx.argmin());yy=np.array([q[0] for q in y]);i=int(yy.argmin())
            if min(xx[j],yy[i])==np.inf: return E,n-1
            if yy[i]<=xx[j]: k=y[i][1];S_-=B[w[i]]-B[k];w[i]=k;at[i]=n;E.append((n,'s',i,k));upd(i)
            else: cut[j]=1;E.append((n,'k',j%64,3-j//64))
    return E,p+T
def wd(E,t):
    c=np.full(768,4)
    for n,k,i,w in E:
        if k=='s' and n<=t: c[i]=w
    return c
def judge(E,p,end,st,kv,f):
    d=0.;cur=np.full(768,4);at=np.full(768,p)
    for n,k,i,w in E+[(end,'x',0,0)]:
        if k=='s': d+=st[i,cur[i]]*cum(f[cur[i]],n-at[i]);cur[i]=w;at[i]=n
        elif k=='k': d+=kv[i,3-w]*(end-n)
    return d+sum(st[i,cur[i]]*cum(f[cur[i]],end-at[i]) for i in range(768))
if __name__=='__main__':
    rg=np.random.default_rng(0);print('ramp by width 2 3 4 6',np.round(ramp(np.arange(32))[:4],2).tolist())
    for K in('N4','N8','N16'):
        T=S.LIM[K];p=300;M=S.cap(.5,K,p);o=[]
        for s in range(2):
            q=rg.permutation(32)
            for a,b in((q[:16],q[16:]),(q[16:],q[:16])):
                st,kv=S.prices(x,a);s2,k2=S.prices(x,b);fa,fb=ramp(a),ramp(b);e0,n0=queue(M,p,T,st,kv,fa,'rate');e1,n1=queue(M,p,T,st,kv,fa,'curve');n=min(n0,n1)
                g=[p+int((n-p)*v) for v in(.5,.75,.9,.97)]
                cu=lambda E:[e for e in E if e[0]<=n];o.append((judge(cu(e0),p,n,s2,k2,fb),judge(cu(e1),p,n,s2,k2,fb),n0-p,n1-p,*[int((wd(e0,t)!=wd(e1,t)).sum()) for t in g]))
        o=np.array(o,float);print(K,'held-out damage nats, rate > curve',np.round(o[:,0].mean(),2),np.round(o[:,1].mean(),2),'less %',np.round(100*(1-o[:,1]/o[:,0]),1).tolist(),'| reach',o[:,2:4].mean(0).tolist(),'| heads at another width at .5 .75 .9 .97 of the reach',o[:,4:].mean(0).round().tolist(),flush=True)
