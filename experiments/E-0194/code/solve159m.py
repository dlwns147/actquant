"""solve159m.py (host or gs14 container: numpy + scipy milp / HiGHS): step 159 M, WHEN does each state group take each of its steps 8 > 6 > 4 > last and each KV block its cuts. solve158.py (problem, caps, tokens, ledger, baselines) is imported, not edited; prices price159m.py
  report [--price F] [--cases N8,N4,N16] [--slack 0,.1,.2,.4] [--prompts median|all] [--tl S] [--jobs N] [--out J]     forecast: damage of the exact plan with middle widths against the exact plan with 8 > last only, same prices, same cap
  one CLASS PROMPT SLACK [--price F]       test [--seed]
PROBLEM = solve158's with three ordered times a group, t6 <= t4 <= tL (equal times = one jump), each step its own bytes and price (they add up to the old 8 > last). Same integer program: z[step, k], z[later step, k] <= z[earlier step, k]. The old plans are the special case t6 = t4 = tL, so the optimum can only be lower; the plan with 8 > last only is
        kept if the solver stops by the clock above it
GREEDY  a block comes in at 4 bit; while the cap is broken the cheapest move per freed byte NOW goes: a group any number of steps down in one move (8 > 6, 8 > 4, 8 > L, 6 > 4, ..), or a block one cut
FORECAST LIMITS: the plain sum of units (157b: two lowerings together do .70 of the sum); steps priced by jumps from 8 bit; delays beyond 7,168 flat"""
import os,sys,json,time,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import solve158 as S8,price159m as PM,forks159m as FM
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import coo_matrix
F,PR,B9=S8.F,S8.PR,FM.B;blk,HB,D3,D2,LIM,cap=S8.blk,S8.HB,S8.D3,S8.D2,S8.LIM,S8.cap;ST=(8,6,4,'L')
class Case(S8.Case):
    """x = (T [3, group], t3 [block], t2 [block]); K = never"""
    def __init__(s,A,p,H,M): super().__init__(A,p,H,M);s.c3=np.array([A.steps(n) for n in s.n]).transpose(1,2,0).copy();s.B3=np.asarray(A.Bs,float)
    def freed3(s,x): return sum(s.freed_(x[0][j],s.B3[j]) for j in range(3))+s.freed_(x[1],D3)+s.freed_(x[2],D2)
    def freed_(s,t,b): k=np.arange(s.K);return ((t[:,None]<=k)*(b[:,None] if np.ndim(b) else b)).sum(0)
    def cost3(s,x,parts=False):
        T,t3,t2=x;assert (np.diff(T,axis=0)>=0).all() and (t3>=s.born).all() and (t2>=t3).all() and (s.freed3(x)>=s.need-1e-6).all(),'schedule breaks a rule or the cap';g=lambda c,t:np.append(c,0)[t]
        a=[sum(g(s.c3[j,i],T[j,i]) for i in range(s.G)) for j in range(3)];b=[sum(g(s.ck[i,q],t) for i,t in enumerate(v)) for q,v in enumerate((t3,t2))];return a+b if parts else sum(a)+sum(b)
    def table3(s,x,U):
        """rows of joint159b.py; KV part through solve158's own table and converter"""
        T,t3,t2=x;G=U['groups'];o={n:e for n,e in F.to158(s.table((np.full(s.G,s.K),t3,t2),U),s.p,s.p+s.H)};by={}
        for i in range(s.G):
            a=0
            for k in sorted({int(v) for v in T[:,i] if v<s.K}): b=int((T[:,i]<=k).sum());by.setdefault(int(s.n[k]),[]).append(FM.move(G[i],ST[a],ST[b]));a=b
        for n,mv in by.items(): e=FM.join(n,mv)[1];o[n]=dict(e,**o.get(n,{}))
        return [[n,o[n]] for n in sorted(o)]
wide=lambda x:(np.stack([x[0]]*3),x[1],x[2])      # plan with 8 > last only
def verify(c,x,U):
    """bytes at EVERY token by mk159b.walk = this file's sum, never over the cap -> table"""
    T=c.table3(x,U);V=B9.walk({n:e for n,e in T},c.p,c.p+c.H);f=c.top-c.freed3(x)
    for k,n in enumerate(c.n):
        for m in range(max(n,c.p+1),(c.n[k+1] if k+1<c.K else c.p+c.H+1)): assert V[m][1]==f[k]<=c.M,(m,V[m][1],f[k],c.M)
    return T
def exact(c,tl=60,gap=1e-6,start=None):
    K=c.K;V=[];cost=[]
    def add(q,first,b): o=len(cost);cost.extend(q[first:]-np.append(q[first+1:],0));V.append((o,first,K-first,b));return len(V)-1
    g=[[add(c.c3[j,i],0,c.B3[j,i]) for i in range(c.G)] for j in range(3)];k3=[add(c.ck[b,0],c.born[b],D3) for b in range(c.nb)];k2=[add(c.ck[b,1],c.born[b],D2) for b in range(c.nb)];N=len(cost);R=[];lo=[];r=0
    for o,f,m,b in V: j=np.arange(m-1);R+=[(r+j,o+j+1,np.ones(m-1)),(r+j,o+j,-np.ones(m-1))];lo+=[0]*(m-1);r+=m-1
    for a,b in [*zip(k3,k2),*zip(g[0],g[1]),*zip(g[1],g[2])]: j=np.arange(V[a][2]);R+=[(r+j,V[a][0]+j,np.ones(len(j))),(r+j,V[b][0]+j,-np.ones(len(j)))];lo+=[0]*len(j);r+=len(j)
    row={k:r+i for i,k in enumerate(np.nonzero(c.need>0)[0])};u=HB[4]-HB[3]
    for o,f,m,b in V: j=[k for k in range(f,K) if k in row];R.append((np.array([row[k] for k in j],int),np.array([o+k-f for k in j],int),np.full(len(j),b/u)))
    lo+=[c.need[k]/u-1e-9 for k in row];r+=len(row);A=coo_matrix((np.concatenate([x[2] for x in R]),(np.concatenate([x[0] for x in R]),np.concatenate([x[1] for x in R]))),(r,N)).tocsr();z=np.array(cost);sc=max(abs(z).max(),1e-30);t=time.time()
    o=milp(z/sc,constraints=LinearConstraint(A,lo,np.inf),integrality=np.ones(N),bounds=Bounds(0,1),options=dict(time_limit=tl,mip_rel_gap=gap));x=None;v=np.inf
    if o.x is not None:
        q=lambda j:(lambda w:w[1]+int(np.argmax(o.x[w[0]:w[0]+w[2]]>.5)) if o.x[w[0]:w[0]+w[2]].max()>.5 else K)(V[j]);x=(np.array([[q(j) for j in w] for w in g]),np.array([q(j) for j in k3]),np.array([q(j) for j in k2]));v=c.cost3(x);assert abs(v-o.fun*sc)<=1e-6*max(v,1e-30)+1e-12*sc
    kept=False
    for y in start or []:
        w=c.cost3(y)
        if w<v*(1-1e-9): x,v,kept=y,w,True
    if x is None: raise RuntimeError(o.message)
    bd=o.mip_dual_bound*sc if o.mip_dual_bound is not None else 0.;return x,dict(cost=v,bound=bd,gap=max(0.,1-bd/v) if v>0 else 0.,seconds=time.time()-t,columns=N,start_kept=kept)
def greedy(c,free=None):
    """free = (groups [3, group], KV ranking function) per byte without horizon; None: C now"""
    K=c.K;T=np.full((3,c.G),K);t3=np.full(c.nb,K);t2=t3.copy();lv=np.zeros(c.G,int);w=[];fr=0.;n0=blk(c.p)
    for k in range(K):
        w+=[4]*int((c.born==k).sum())
        while fr<c.need[k]-1e-6:
            q=[]
            for i in range(c.G):
                for b in range(lv[i]+1,4): B=c.B3[lv[i]:b,i].sum();q.append(((c.c3[lv[i]:b,i,k].sum() if free is None else (free[0]*c.B3)[lv[i]:b,i].sum())/B,0,i,b))
            for b,v in enumerate(w):
                if v>2: q.append(((c.ck[b,4-v,k]/(D3 if v==4 else D2)) if free is None else free[1](4-v,b,len(w)),1,b,v-1))
            _,kd,i,b=min(q)
            if kd==0: T[lv[i]:b,i]=k;fr+=c.B3[lv[i]:b,i].sum();lv[i]=b
            else:
                if w[i]==4: t3[i]=k;fr+=D3
                else: t2[i]=k;fr+=D2
                w[i]=b
    return T,t3,t2
def nohorizon(c,A): _,fk=A.free();return greedy(c,(A.freestep(),lambda cut,b,n:fk[cut,min(3,int(4*(1-(b+1)/n))) if n>1 else 0]))
def solve(A,p,H,M,tl=60,base=True):
    c=Case(A,p,H,M);y,i0=S8.exact(c,tl);o={'8>L':wide(y),'greedy 8>L':wide(S8.greedy(c))};g=np.argsort(c.cs[:,0]/c.B)
    if base: o.update(JK=wide(S8.queue(c,S8.ranked([4,'all',3]))),JL=wide(S8.queue(c,S8.ranked([4,3,'all']))),JLg=wide(S8.queue(c,S8.ranked([4,3,'g'],g))))
    o['greedy']=greedy(c);o['no horizon']=nohorizon(c,A);assert abs(c.cost3(o['8>L'])-i0['cost'])<1e-6*max(i0['cost'],1e-9);o['exact'],i=exact(c,tl,start=[o['8>L'],o['greedy']]);return c,o,{k:c.cost3(v) for k,v in o.items()},i,i0
def onecase(a):
    f,k,p,s,tl=a;H=LIM[k];M=int(cap(p,H)*(1+s));A=PM.Price(PM.prices(np.load(f)),p,PR.surv(k,H));U=F.units()
    try: c,o,v,i,i0=solve(A,p,H,M,tl)
    except (ValueError,RuntimeError) as e: return f' {k:3} {p:5} {s:.2f} | not solved: {e}',None
    if v['8>L']<=0: return f' {k:3} {p:5} {s:.2f} | nothing has to go down under this cap',None
    tb={q:verify(c,o[q],U) for q in('exact','greedy','8>L')};T=o['exact'][0];d=lambda a,b:100*(1-v[a]/v[b]);end=(T<c.K).sum(0);w=lambda x,i:'>'.join(str(ST[j+1])+f'@{c.n[t]}' for j,t in enumerate(x[0][:,i]) if t<c.K);lone=[sum(T[j,g]<c.K and (j==2 or T[j,g]<T[j+1,g]) for g in range(c.G)) for j in range(3)]
    pa=c.cost3(o['exact'],True);pb=c.cost3(o['8>L'],True);t=f" {k:3} {p:5} {s:.2f} | {v['8>L']:8.4g} ({i0['gap']:.0e}) | {v['exact']:8.4g} ({i['gap']:.0e}, {i['seconds']:.0f} s) | {d('exact','8>L'):5.1f} (at most {100*(1-i['bound']/v['8>L']):.1f}) | greedy {d('greedy','greedy 8>L'):5.1f}, greedy over exact {100*(v['greedy']/v['exact']-1):.1f}, no horizon over exact {100*(v['no horizon']/v['exact']-1):.1f} | over exact, %: JK {100*(v['JK']/v['exact']-1):.0f} JL {100*(v['JL']/v['exact']-1):.0f} JLg {100*(v['JLg']/v['exact']-1):.0f} | groups that rest at 6 / at 4 bit for a while {lone[0]} / {lone[1]}, that end at 8 / 6 / 4 / last {[int((end==j).sum()) for j in range(4)]}"
    t+=f"\n      state damage {sum(pb[:3]):.3g} > {sum(pa[:3]):.3g}, KV {sum(pb[3:]):.3g} > {sum(pa[3:]):.3g} nats a text; first event {min(e[0] for e in tb['8>L'])} > {min(e[0] for e in tb['exact'])}; steps: "+', '.join(f"g{g:02d} {w(o['exact'],g)}" for g in np.argsort(T[0]) if end[g]);return t,dict(cls=k,prompt=p,slack=s,cap=M,cost={q:float(x) for q,x in v.items()},gap=i['gap'],gap0=float(i0['gap']),gain=d('exact','8>L')/100,x={q:[u.tolist() for u in o[q]] for q in('exact','greedy','8>L')},tab=tb)
def cases(names,slack,prompts):
    o=[]
    for k in names: q=np.percentile(PR.LENS[k]['prompt'],(50,) if prompts=='median' else (10,50,90)).astype(int);o+=[(k,int(p),s) for p in q for s in slack]
    return o
def report(f,names,slack,prompts,tl,jobs,out):
    import multiprocessing as mp
    a=str(np.load(f)['assumed']) if 'assumed' in np.load(f).files else '';print(f"prices {f}{' *** SYNTHETIC, '+a+' ***' if a else ''}\nforecast damage in nats a text (plain sum over units); slack = share of the cap above the least cap; gain = exact with 8>6>4>last against exact with 8>last only\n class prompt slack | 8>L only (gap) | with middle widths (gap, s) | gain % | ..");J=[];C=cases(names,slack,prompts)
    with mp.get_context('fork').Pool(min(jobs,len(C))) as q:
        for t,j in q.imap(onecase,[(f,*c,tl) for c in C],1): print(t,flush=True);j and J.append(j)
    print('GAIN %, class x slack (mean over prompts)'+(' *** SYNTHETIC ***' if a else ''));[print(f'  {k:4} '+'  '.join(f"{s:.2f}: {100*np.mean([j['gain'] for j in J if (j['cls'],j['slack'])==(k,s)]):5.1f}" for s in slack if any((j['cls'],j['slack'])==(k,s) for j in J))) for k in names]
    if out: json.dump(J,open(out,'w'))
class Toy(S8.Toy):
    def __init__(s,r,G,p,H): super().__init__(r,G,p,H);q=r.dirichlet((1,1,1),G).T;s.sh=q;w=r.dirichlet((2,2,2),G).T;s.Bs=np.round(w*s.B);s.Bs[2]=s.B-s.Bs[:2].sum(0)
    def steps(s,n): return s.sh*s.state(n)
def brute(c):
    """all schedules, forward over the grid; state = (stage of every group, width of every block)"""
    import itertools;Q={((0,)*c.G,()):0.};cb=np.concatenate([np.zeros((1,c.G)),np.cumsum(c.B3,0)])
    for k in range(c.K):
        N={};nw=int((c.born==k).sum())
        for (g,w),v in Q.items():
            w=w+(4,)*nw
            for g2 in itertools.product(*[range(q,4) for q in g]):
                a=v+sum(c.c3[g[i]:g2[i],i,k].sum() for i in range(c.G));f=sum(cb[g2[i],i] for i in range(c.G))
                for w2 in itertools.product(*[range(2,q+1) for q in w]):
                    if f+sum((q<4)*D3+(q<3)*D2 for q in w2)<c.need[k]-1e-6: continue
                    e=a+sum((c.ck[b,0,k] if w[b]==4 and q<4 else 0)+(c.ck[b,1,k] if w[b]>2 and q==2 else 0) for b,q in enumerate(w2))
                    if e<N.get((g2,w2),1e99): N[g2,w2]=e
        Q=N
    return min(Q.values()) if Q else None
def test():
    r=np.random.default_rng(1);n=0;lower=0
    while n<40:
        G=int(r.integers(1,3));p=int(r.choice([60,300,520]));H=int(r.integers(3,6))*128;t=Toy(r,G,p,H);nb=blk(p+H)
        if nb>4: continue
        M=S8.UB+S8.WIN+nb*HB[4]-r.uniform(.3,.98)*(t.B.sum()+nb*(D3+D2))
        try: c=Case(t,p,H,M)
        except ValueError: continue
        x,i=exact(c);b=brute(c);assert abs(i['cost']-b)<1e-7*max(b,1),(i['cost'],b);y,j=S8.exact(c);assert b<=j['cost']+1e-9;lower+=b<j['cost']-1e-9;assert c.cost3(greedy(c))>=b-1e-9;n+=1
    print(n,'small cases: integer program with three steps a group = brute force PASS; below the plan with 8 > last only in',lower);U=F.units()
    for kind in('half','bytes'):
        P=PM.assumed(kind)
        for kl,p in(('N4',57),('N8',829)): A=PM.Price(PM.prices(P),p,PR.surv(kl,LIM[kl]));c,o,v,i,i0=solve(A,p,LIM[kl],cap(p,LIM[kl]),40);[verify(c,x,U) for x in o.values()];assert all(v[q]>=i['bound']*(1-1e-6) for q in v) and v['exact']<=v['8>L']*(1+1e-9);T=c.table3(o['8>L'],U);assert T==F.to158(c.table((o['8>L'][0][0],*o['8>L'][1:]),U),p,p+c.H) or [e.get('k') for _,e in T]==[e.get('k') for _,e in F.to158(c.table((o['8>L'][0][0],*o['8>L'][1:]),U),p,p+c.H)];print(f"  {kind} {kl} prompt {p}: 8>L only {v['8>L']:.4g}, middle widths {v['exact']:.4g}, gap {i['gap']:.0e} in {i['seconds']:.0f} s; bytes of all orders at every token by mk159b.walk PASS",flush=True)
    print('solve159m TEST PASS')
if __name__=='__main__':
    v=sys.argv[1:];g=lambda k,d=None:v[v.index(k)+1] if k in v else d;f=g('--price',PM.OUT)
    if v[0]=='test': test()
    elif v[0]=='report': report(f,g('--cases','N8,N4,N16').split(','),[float(s) for s in g('--slack','0,.1,.2,.4').split(',')],g('--prompts','median'),float(g('--tl',60)),int(g('--jobs',8)),g('--out'))
    else: print(onecase((f,v[1],int(v[2]),float(v[3]),float(g('--tl',60))))[0])
