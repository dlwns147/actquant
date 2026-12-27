"""solve164m.py (host or gs14; numpy, scipy): solve164.py with MIDDLE WIDTHS of the state. Every head by itself goes 8 > 6 > 4 > last (A2's width), every KV head's K or V 4 > 3 > 2. No groups
PRICES   level w of head x costs D_x(w) = 1/2 I_w - 1/2 I_8 nats a token (price164.widths: step 103 / p164h, every width measured; made non-decreasing as the width falls), k and time profile of price164.npz. Minus I_8, because KL(R || row) = I_w + I_8 of this head + 2 I_8 of all others = floor + (I_w - I_8) (why_floor164.py). The floor is the same for all plans and stands beside the numbers, once a text
         heads that 6 or 4 bit do not serve (use164m.json) stay at the width above
TWO QUEUES  all state steps share one time profile G_state(n), all KV cuts share G_kv(n) and the factor m(n) of their bytes. So inside a memory the order by nats a byte never changes: two fixed rankings, and the only thing time decides is WHICH memory pays next. A step that is dearer per byte than the one after it is joined with it (convex hull of the head)
EXACT    dynamic program over (steps done in the state queue, in the KV queue) at every grid token, single steps, no chunks. BOUND = Lagrangian over single hull steps with the multipliers of a linear program (valid for every schedule, those off the hull or out of the ranking too). gap = plan over bound
PLANS    exact | greedy (online: next step of the queue that is cheaper per byte now) | fixed (one joint ranking, taken at 4,224 tokens) | SL state last (exact: all KV to 2 bit, then the state, each step as late as it can) | JKu KV to 3, state, KV to 2 | KVO state fixed from the prompt's end at the cheapest widths that fit at the last token, KV gradual | STAT everything fixed from the prompt's end, best choice that fits
         each with middle widths (m) and with 8 > last only (L)
CAPS     today's cap + d MB. At d = 0 everything has to be at its last width at the last token: today's cap IS that sum. Tighter caps exist only if heads may go below A2's width: 'deep' = down to 2 bit by the same prices, at most 1.25 MB (2 KV blocks = 268 tokens); the driver has no such stores: forecast only
  report [--cases N16,N8,N4] [--d MB,..] [--p 60,..] [--jobs N] [--out J]   |   test
TABLE    [[n, {"m": [[6, [x ..]], [4, [x ..]]], "s": [[x ..]], "l": [["K"|"V", layer, head, width] ..]}] ..]"""
import os,sys,json,time
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,types,multiprocessing as mp
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import price164 as P4,solve164 as S4
F,PR,cap,LIM,WIN,UB,blk=P4.F,P4.PR,S4.cap,S4.LIM,S4.WIN,S4.UB,S4.blk;IX={2:0,3:1,4:2,6:3,8:4};cost=F.cost
def levels(aw):
    """[768, 5] prices at 2 3 4 6 8 -> damage above 8 bit, non-decreasing as the width falls"""
    return np.maximum.accumulate((aw-aw[:,4:])[:,::-1],1)[:,::-1]
def hull(b,a):
    """points (bytes freed, damage), first (0, 0) -> indices on the lower convex hull; the last point is always kept"""
    q=[0]
    for i in range(1,len(b)):
        while len(q)>1 and (a[q[-1]]-a[q[-2]])*(b[i]-b[q[-1]])>=(a[i]-a[q[-1]])*(b[q[-1]]-b[q[-2]]): q.pop()
        q.append(i)
    return q
def squeue(D,w,use,mid,deep=False,on_hull=True):
    """steps of all heads in the order of nats a byte: (x, to width, bytes, damage)"""
    o=[]
    for x in range(768):
        if w[x]==8: continue
        p=[8]+([v for v in(6,4) if v>w[x] and use[v][x]] if mid else [])+[int(w[x])]+([v for v in(3,2) if v<w[x]] if deep else []);b=[float(cost(8)-cost(v)) for v in p];a=[float(D[x,IX[v]]) for v in p];q=hull(b,a)
        o+=[(x,p[j],b[j]-b[i],a[j]-a[i]) for i,j in zip(q,q[1:])]
    k=sorted(range(len(o)),key=lambda i:(o[i][3]/o[i][2],-o[i][1],o[i][0]));return [o[i] for i in k]
def kqueue(a,stages=False):
    """KV steps: (unit, to width, bytes a block, damage)"""
    o=[]
    for i in range(64):
        b=[0.,4096.,4096.+S4.D2[i]];c=[0.,a[i,0],a[i,0]+a[i,1]];q=[0,1,2] if stages else hull(b,c);o+=[(i,4-v,b[v]-b[u],c[v]-c[u]) for u,v in zip(q,q[1:])]
    return sorted(o,key=lambda z:(-z[1] if stages else 0,z[3]/z[2],-z[1],z[0]))
class Case:
    def __init__(s,A,p,H,M,Q,kv):
        s.p,s.H,s.M=p,H,M;s.n=np.array([p]+F.grid(p,p+H));s.K=len(s.n);s.m=np.array([blk(n) for n in s.n]);G=np.array([A.G(n) for n in s.n]);s.G=G.T;s.g=np.array([-np.diff(np.append(v,0.)) for v in s.G]);s.Q,s.V,s.V3=Q,kqueue(kv),kqueue(kv,True);s.need=UB+WIN+s.m*S4.B4-M
        c=lambda q,j:np.append(0,np.cumsum([z[j] for z in q]));s.SB,s.SA,s.KB,s.KA=c(Q,2),c(Q,3),c(s.V,2),c(s.V,3);s.K3B,s.K3A=c(s.V3,2),c(s.V3,3)
        if s.SB[-1]+s.m[-1]*s.KB[-1]<s.need[-1]-1e-6: raise ValueError('no schedule fits')
    def cost(s,P): i,j,st=P;KB,KA=(s.K3B,s.K3A) if st else (s.KB,s.KA);assert (np.diff(i)>=0).all() and (np.diff(j)>=0).all() and (s.SB[i]+s.m*KB[j]>=s.need-1e-6).all();return float(s.g[0]@s.SA[i]),float(s.g[1]@KA[j])
def exact(c):
    I,J=len(c.SB),len(c.KB);L=[];pv=0.
    for k in range(c.K):
        f=c.g[0][k]*c.SA[:,None]+c.g[1][k]*c.KA[None]+pv;f[c.SB[:,None]+c.m[k]*c.KB[None]<c.need[k]-1e-6]=np.inf;L.append(f);pv=np.minimum.accumulate(np.minimum.accumulate(f,0),1)
    i=np.zeros(c.K,int);j=i.copy();a,b=I-1,J-1
    for k in range(c.K-1,-1,-1): a,b=np.unravel_index(L[k][:a+1,:b+1].argmin(),(a+1,b+1));i[k],j[k]=a,b
    return i,j,False
def bound(c,per=14):
    """valid lower bound: multipliers from a linear program on joined steps, Lagrangian on the single hull steps"""
    if c.need.max()<=0: return 0.
    ch=np.array_split(np.arange(len(c.Q)),max(1,round(len(c.Q)/per)));d=lambda q,j:np.array([z[j] for z in q]);sb,sa,kb,ka=d(c.Q,2),d(c.Q,3),d(c.V,2),d(c.V,3);q=types.SimpleNamespace(K=c.K,S=len(ch),w=np.arange(len(ch)))
    C=np.concatenate([np.array([sa[i].sum() for i in ch])[:,None]*c.G[0],ka[:,None]*c.G[1]]);B=np.concatenate([np.array([sb[i].sum() for i in ch])[:,None]*np.ones(c.K),kb[:,None]*c.m]);q.C,q.sv,q.w=C,B,np.arange(len(C));lam=S4.dual(q,np.arange(len(C)),False,c.need,1)      # the order inside a queue needs no constraint: cheaper first by itself
    C=np.concatenate([sa[:,None]*c.G[0],ka[:,None]*c.G[1]]);B=np.concatenate([sb[:,None]*np.ones(c.K),kb[:,None]*c.m]);R=C-np.cumsum((lam*B)[:,::-1],1)[:,::-1];return float(lam@c.need+np.minimum(R.min(1),0).sum())
def online(c,pick,stages=False):
    """pick(i, j, k) -> True: the state pays next"""
    KB=c.K3B if stages else c.KB;i=j=0;o=[]
    for k in range(c.K):
        while c.SB[i]+c.m[k]*KB[j]<c.need[k]-1e-6:
            s=(pick(i,j,k) or j==len(KB)-1 or c.m[k]==0) and i<len(c.Q)
            if s: i+=1
            else: j+=1
        o.append((i,j))
    return *np.array(o).T,stages
def plans(c):
    r=np.argmin(abs(c.n-4224));z=lambda k:lambda i,j,_k:i<len(c.Q) and c.Q[i][3]/c.Q[i][2]*c.G[0][_k if k is None else k]<=c.V[j][3]/c.V[j][2]*c.G[1][_k if k is None else k]/max(c.m[_k if k is None else k],1) if j<len(c.V) else True
    o=dict(exact=exact(c),greedy=online(c,z(None)),fixed=online(c,z(r)),SL=online(c,lambda i,j,k:False),JKu=online(c,lambda i,j,k:j>=64,True));e=c.need[-1]-c.m[-1]*c.KB;i0=int(np.searchsorted(c.SB,e[-1]-1e-6));j=[]
    for k in range(c.K): j.append(int(np.nonzero(c.SB[i0]+c.m[k]*c.KB>=c.need[k]-1e-6)[0][0]))
    o['KVO']=(np.full(c.K,i0),np.maximum.accumulate(j),False);i=np.searchsorted(c.SB,e-1e-6);ok=i<len(c.SB);t=np.where(ok,c.G[0][0]*c.SA[np.minimum(i,len(c.SB)-1)]+c.G[1][0]*c.KA,np.inf);b=int(t.argmin());o['STAT']=(np.full(c.K,i[b]),np.full(c.K,b),False);return o
def table(c,P,w):
    """entries of the driver; what goes through several steps at one token gets one entry"""
    o={};a=b=0;V=c.V3 if P[2] else c.V
    for k in range(c.K):
        i,j=P[0][k],P[1][k];e={};s={x:v for x,v,_,_ in c.Q[a:i]};l={x:v for x,v,_,_ in V[b:j]};a,b=i,j
        for v in(6,4):
            q=sorted(x for x,y in s.items() if y==v and w[x]!=v)
            if q: e.setdefault('m',[]).append([v,q])
        q=sorted(x for x,y in s.items() if y<=w[x])
        if q: e['s']=[q]
        if l: e['l']=[['KV'[x//32],x%32//4,x%4,l[x]] for x in sorted(l)]
        if e: o[int(c.n[k])]=e
    return [[n,o[n]] for n in sorted(o)]
def walk(T,p,end,w):
    """bytes at n = p + 1 .. end from the table alone"""
    kv=np.full(64,4);st=np.full(768,8);E={n:e for n,e in T};o=[];C={v:cost(v) for v in(2,3,4,6,8)}
    for n in range(p,end+1):
        e=E.pop(n,None)
        if e or n==p:
            e=e or {}
            for v,q in e.get('m',[]):
                for x in q: assert st[x]>v>w[x];st[x]=v
            for x in(x for g in e.get('s',[]) for x in g): assert st[x]>w[x];st[x]=w[x]
            for r,l,h,v in e.get('l',[]): i=32*(r=='V')+4*l+h;assert v<kv[i];kv[i]=v
            sb=96+sum(C[int(v)] for v in st);pb=sum({4:17408,3:13312,2:(9472,9216)[i//32]}[int(v)] for i,v in enumerate(kv))
        o.append(sb+WIN+blk(n)*pb)
    assert not E;return np.array(o[1:]),st,kv
# ---------------------------------------------------------------- report
PL=('exact','greedy','fixed','SL','JKu','KVO','STAT')
def load(f=P4.OUT): P=P4.load(f);aw,src=P4.widths();u=json.load(open(HERE+'/use164m.json'));return P,levels(aw),{int(k):v for k,v in u.items()},src
def one(a):
    k,p,d=a;P,D,use,src=load();w=P['width'].astype(int);H=LIM[k];M=int(cap(p,H)+d*1e6);S=PR.surv(k,H);A=P4.Price(P,p,S);kv=A.a('a_kv',p);t0=time.time();o=[];J=[]
    for nm,mid,deep in(('L',0,0),('m',1,0),('deep',1,1)):
        if d<0 and not deep: continue
        try: c=Case(A,p,H,M,squeue(D,w,use,mid,deep),kv)
        except ValueError as e: o.append(f'   {nm:4} {e}');continue
        R=plans(c);v={q:sum(c.cost(z)) for q,z in R.items()};b=bound(c);e=R['exact']
        if not deep:
            for q,z in R.items(): T=table(c,z,w);y,st,_=walk(T,p,p+H,w);assert (y<=M).all(),(nm,q);J.append(dict(cls=k,prompt=p,d=d,kind=nm,plan=q,cost=v[q],bound=b if q=='exact' else None,tab=T))
            y,st,q4=walk(table(c,e,w),p,p+H,w);en=f"; at the end heads at 8 / 6 / 4 / last {[int(((st==x)&(st>w)).sum()) for x in(8,6,4)]+[int((st==w).sum())]}, KV units at 4 / 3 / 2 {[int((q4==x).sum()) for x in(4,3,2)]}"
        else: en=''
        o.append(f'   {nm:4} '+' '.join(f'{q} {v[q]:.3g}' for q in PL)+f" | bound {b:.3g}, gap {100*(v['exact']/b-1) if b>0 else 0:.1f} % | parts of exact: state {c.cost(e)[0]:.3g}, KV {c.cost(e)[1]:.3g}{en}")
    fl=np.interp(np.log2(np.arange(1,H+1)),np.log2([(x*(y-1))**.5 for x,y in P4.WINS]),P['floor']);n0=max(int((UB+WIN+np.array([blk(n) for n in range(p,p+H)])*S4.B4-M<=0).sum()),0);floor=float(S[n0+1:]@fl[:len(S)-n0-1]) if n0<H-1 else 0.;return f' {k} prompt {p}, cap {M/1e6:.1f} MB (today {d:+g}); first lowering at {n0+p} tokens, the floor of any plan {floor:.2f} nats a text; {time.time()-t0:.0f} s\n'+'\n'.join(o),J
def report(cs,ds,ps,jobs,out):
    P,_,_,src=load();print(f'FORECAST, nats a text over the answers of the class (floor apart). State prices: {src}, every width; KV: {P["src"]}, constant {P["kv_from"]}. L = 8 > last only, m = 8 > 6 > 4 > last, deep = below A2 too (not buildable now)',flush=True);J=[]
    with mp.get_context('fork').Pool(jobs) as q:
        for t,j in q.imap(one,[(k,p,d) for k in cs for p in ps for d in ds],1): print(t,flush=True);J+=j
    if out: json.dump(J,open(out+'.new','w'));os.replace(out+'.new',out)
def test():
    import itertools;r=np.random.default_rng(0);w_=[]
    for n in range(300):      # small: 2 heads of 3 steps with any prices, 2 KV units of 2 cuts; brute force over ALL level paths (off the hull and out of the ranking too)
        c=Case.__new__(Case);c.K=int(r.integers(2,5));c.G=np.sort(r.random((2,c.K)),1)[:,::-1]+.05;c.g=np.array([-np.diff(np.append(v,0.)) for v in c.G]);c.m=np.arange(1,c.K+1)*1.;HB=[np.append(0,np.cumsum(r.integers(1,6,3)))*1. for _ in range(2)];HA=[np.append(0,np.cumsum(r.exponential(1,3))) for _ in range(2)];KB=[np.array([0,4,7.75])]*2;KA=[np.append(0,np.cumsum(r.exponential(1,2))) for _ in range(2)]
        st=lambda B,A:sorted([(x,j,B[x][j]-B[x][i],A[x][j]-A[x][i]) for x in(0,1) for q in[hull(B[x],A[x])] for i,j in zip(q,q[1:])],key=lambda z:z[3]/z[2]);c.Q,c.V=st(HB,HA),st(KB,KA);cu=lambda q,j:np.append(0,np.cumsum([z[j] for z in q]));c.SB,c.SA,c.KB,c.KA=cu(c.Q,2),cu(c.Q,3),cu(c.V,2),cu(c.V,3);c.need=np.maximum.accumulate(r.random(c.K))*r.uniform(.3,.99)*(c.SB[-1]+c.KB[-1])
        X=np.array(list(itertools.product(range(4),range(4),range(3),range(3))));by=lambda k:HB[0][X[:,0]]+HB[1][X[:,1]]+c.m[k]*(KB[0][X[:,2]]+KB[1][X[:,3]]);le=(X[:,None]<=X[None]).all(-1);f=0.
        for k in range(c.K): f=np.where(by(k)>=c.need[k]-1e-9,c.g[0][k]*(HA[0][X[:,0]]+HA[1][X[:,1]])+c.g[1][k]*(KA[0][X[:,2]]+KA[1][X[:,3]])+f,np.inf);f_=f;f=np.where(le,f[:,None],np.inf).min(0)
        b=f_.min();c.V3=c.V;c.K3B,c.K3A=c.KB,c.KA;v=sum(c.cost(exact(c)));l=bound(c,1);assert l<=b+1e-6 and v>=b-1e-9,(l,b,v);w_.append(v/b-1)
    print(f'300 small cases: bound <= brute force over all paths <= dynamic program PASS; over the optimum: median {100*np.median(w_):.1f} %, 90 % of cases below {100*np.percentile(w_,90):.1f} % (units as large as the need)')
    P,D,use,_=load();w=P['width'].astype(int);ls=np.array([D[x,IX[int(w[x])]] for x in range(768)]);H=5120;S=PR.surv('N4',H);Z=dict(P,a_st=np.repeat(ls[None],3,0));A=P4.Price(Z,60,S);M=cap(60,H);c0=S4.Case(A,60,H,M,w);t,i=S4.exact(c0,tl=60);t2,i2=S4.last(c0,tl=60);c=Case(A,60,H,M,squeue(D,w,use,0),A.a('a_kv',60));R=plans(c);v={q:sum(c.cost(z)) for q,z in R.items()};b=bound(c);print(f'N4 without middle widths against solve164.py: exact {v["exact"]:.4f} (its own {i["cost"]:.4f}), bound {b:.4f} ({i["bound"]:.4f}), state last {v["SL"]:.4f} ({i2["cost"]:.4f})');assert abs(v['exact']/i['cost']-1)<.02 and abs(b/i['bound']-1)<.01 and abs(v['SL']/i2['cost']-1)<.02
    c=Case(A,60,H,M,squeue(D,w,use,1),A.a('a_kv',60));assert bound(c)<=b*1.0001;R=plans(c)
    for q,z in R.items():
        y,_,_=walk(table(c,z,w),60,60+H,w);KB=c.K3B if z[2] else c.KB;f=UB+WIN+c.m*S4.B4-c.SB[z[0]]-c.m*KB[z[1]];assert (y<=M).all() and all(y[n-61]==f[k] for k,n in enumerate(c.n) if n>60),q
        assert sum(c.cost(z))>=sum(c.cost(R['exact']))-1e-9,q
    print('with middle widths: bytes at every token from the table = program, all plans under the cap, none below exact PASS\nsolve164m TEST PASS')
if __name__=='__main__':
    v=sys.argv[1:];g=lambda k,d:v[v.index(k)+1] if k in v else d;n=lambda s:[float(x) for x in s.split(',')]
    test() if v[0]=='test' else report(g('--cases','N16,N8,N4').split(','),n(g('--d','-1.2,-0.6,0,1,2,4,8,16')),[int(x) for x in n(g('--p','60'))],int(g('--jobs',6)),g('--out',None))
