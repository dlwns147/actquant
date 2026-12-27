"""sl164.py (numpy, scipy): SL*, the FAIR STATE LAST (partner p85): solve158's integer program with one more rule, and its use. solve158 / sched158 are imported, not edited
  SL*   a state group may go down only at a grid token where, after that token's cuts, NO stored block is at 4 or 3 bit (and at least one block is stored); blocks that arrive later may be cut later. Which block, entry width (4, 3, 2), order of the groups: free. JLg and JLp are points of it, exact (SEARCH) is the same program without the rule
        program: y[k] = 1 needs every stored block at 2 bit at k; group i may be down at k and not at k - 1 only if y[k] = 1
  grid [--price F] [--cases N8,N4,N16] [--tl S] [--jobs N] [--out J]   exact against SL*, prompts 60 1024 4096, slack 0 .1 .2 .4: cost, both tables; J = all of it (own format and joint158's)
        CERTAIN gain = 1 - exact's cost / SL*'s lower bound (holds whatever the solver left open); SL* = the best of the program, JLg and JLp, then a local search over the tokens at which groups may go (with these fixed the program is small)
  spec [--price F] [--tl S] [--jobs N] [--out DIR]      replay on the 16 withheld texts: f158L_00..05 (names with 158 so that run158.sh takes them), sched164.json. Rows a text: R + 2 caps x SEARCH SL* JLg JK GREEDY NOHORIZON; 3 texts a part (39 rows)
        cap A = mk140.cap(prompt, 8,192), as step 157a / sched158; cap B = the slack of .05 .1 .15 .2 .3 .4 with the largest forecast difference SL* - exact in nats, mean over all 16 FIT prompts. Reader read164.py
  test
  --a2  with any of them: widths, bytes and prices of A2 (as161.py; default price161.npz). grid --price none = the synthetic prices (test only). spec is for HX1017 only"""
import os,sys,json,time,pickle,hashlib
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,multiprocessing as mp
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE);A2='--a2' in sys.argv
if A2: import as161;as161.load('solve158')
import solve158 as Q
F,PR,MK=Q.F,Q.PR,Q.F.MK;from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import coo_matrix
ARM=('SEARCH','SL*','JLg','JK','GREEDY','NOHORIZON');SLACK=(.05,.1,.15,.2,.3,.4);GRID=[(k,p,s) for k in('N8','N4','N16') for p in(60,1024,4096) for s in(0.,.1,.2,.4)]
def program(c,last,tl=120,gap=1e-6,form='yf',Y=None):
    """solve158.exact, and with last = True the rule of SL*"""
    K=c.K;V=[];cost=[]
    def add(q,first,b): V.append((len(cost),first,K-first,b));cost.extend(q[first:]-np.append(q[first+1:],0));return len(V)-1
    s=[add(c.cs[i],0,c.B[i]) for i in range(c.G)];k3=[add(c.ck[b,0],c.born[b],Q.D3) for b in range(c.nb)];k2=[add(c.ck[b,1],c.born[b],Q.D2) for b in range(c.nb)];U=list(V);y0=len(cost);cost+=[0.]*(2*K if last else 0);N=len(cost);I=[];J=[];X=[];lo=[];r=0
    def rows(n,*T,rhs=0.):      # sum of coefficient x column >= rhs, n rows
        nonlocal r
        for i,j,v in T: I.append(r+i);J.append(j);X.append(np.full(len(i),float(v)) if np.isscalar(v) else v)
        lo.extend([rhs]*n if np.isscalar(rhs) else rhs);r+=n
    for o,f,m,b in U: a=np.arange(m-1);rows(m-1,(a,o+a+1,1),(a,o+a,-1))
    for a,b in zip(k3,k2): j=np.arange(V[a][2]);rows(len(j),(j,V[a][0]+j,1),(j,V[b][0]+j,-1))
    need=np.nonzero(c.need>0)[0];at={k:i for i,k in enumerate(need)};T=[]
    for o,f,m,b in U: k=np.array([k for k in range(f,K) if k in at],int);T.append((np.array([at[q] for q in k],int),o+k-f,b/Q.D3))
    rows(len(need),*T,rhs=[c.need[k]/Q.D3-1e-9 for k in need])
    if last:
        for b in k2: o,f,m,_=V[b];a=np.arange(m);rows(m,(a,o+a,1),(a,y0+f+a,-1))
        for i in s: o=V[i][0];a=np.arange(K);rows(K,(a,y0+a,1),(a,o+a,-1),(a[1:],o+a[:-1],1))
        if 'f' in form:      # f[k] = some group is down at k; tight: a block born at k_b that is stored at the first drop is at 2 bit from then on
            f0=y0+K;a=np.arange(K-1);rows(K-1,(a,f0+a+1,1),(a,f0+a,-1));rows(K,(np.arange(K),y0+np.arange(K),1),(np.arange(K),f0+np.arange(K),-1),(np.arange(1,K),f0+np.arange(K-1),1))
            for i in s: a=np.arange(K);rows(K,(a,f0+a,1),(a,V[i][0]+a,-1))
            for b in k2:
                o,f,m,_=V[b];a=np.arange(m);rows(m,(a,o+a,1),(a,f0+f+a,-1),*([(a,np.full(m,f0+f-1),1)] if f else []))
        if 'g' in form:      # the same for every group
            for i in s:
                for b in k2: o,f,m,_=V[b];a=np.arange(m);q=V[i][0];rows(m,(a,o+a,1),(a,q+f+a,-1),*([(a,np.full(m,q+f-1),1)] if f else []))
    ub=np.ones(N)
    if last: ub[y0:]=[(c.born<=k).any() for k in range(K)]*2
    lb=np.zeros(N)
    if Y is not None:
        for b in k2:      # at 2 bit from the first drop token at or after its birth
            o,f,m,_=V[b];k=next((q for q in Y if q>=f),None)
            if k is not None: lb[o+k-f:o+m]=1
        ok=np.zeros(K,bool);ok[list(Y)]=True;a=np.nonzero(~ok)[0]
        for i in s: o=V[i][0];q=a[a>0];rows(len(q),(np.arange(len(q)),o+q-1,1),(np.arange(len(q)),o+q,-1));ub[o]=float(ok[0])
    A=coo_matrix((np.concatenate(X),(np.concatenate(I),np.concatenate(J))),(r,N)).tocsr();z=np.array(cost);sc=max(abs(z).max(),1e-30);t=time.time();o=milp(z/sc,constraints=LinearConstraint(A,lo,np.inf),integrality=np.ones(N),bounds=Bounds(lb,ub),options=dict(time_limit=tl,mip_rel_gap=gap));bd=o.mip_dual_bound*sc if o.mip_dual_bound is not None else 0.
    if o.x is None: return None,dict(cost=np.inf,bound=bd,gap=np.inf,seconds=time.time()-t,message=o.message)
    def g(j): q=o.x[V[j][0]:V[j][0]+V[j][2]]>.5;return V[j][1]+int(q.argmax()) if q.any() else K
    x=tuple(np.array([g(j) for j in q]) for q in(s,k3,k2));v=c.cost(x);assert abs(v-o.fun*sc)<=1e-6*max(v,1e-30)+1e-9*sc,(v,o.fun*sc);return x,dict(cost=v,bound=bd,gap=o.mip_gap,seconds=time.time()-t)
def fixed(c,Y,tl=20,gap=1e-4):
    """best state last schedule whose groups go down only at grid places Y, where all stored blocks must be at 2 bit: solve158.exact's program with fixed columns"""
    return program(c,False,tl,gap,Y=sorted(Y))
def improve(c,x,seconds):
    """local search on the set of drop tokens, from schedule x: move, take out, add one; the inside is solved to 1e-4"""
    K=c.K;Y=frozenset(int(t) for t in x[0] if t<K);v=c.cost(x);t0=time.time();seen={Y};first=int(np.argmax((c.born[:,None]<=np.arange(K)).any(0)));step=max(K//12,1)
    def ask(Z):
        nonlocal x,v,Y
        Z=frozenset(Z)
        if Z in seen or time.time()-t0>seconds: return False
        seen.add(Z);y,i=fixed(c,Z)
        if y is None or i['cost']>=v*(1-1e-6): return False
        x,v,Y=y,i['cost'],frozenset(int(t) for t in y[0] if t<K);return True
    ask(Y);go=True
    while (go or step>1) and time.time()-t0<seconds:
        if not go: step=max(step//2,1)
        go=False
        for y in sorted(Y):
            for d in(-step,step):
                if y in Y and first<=y+d<K: go|=ask((Y-{y})|{y+d})
            if len(Y)>1 and y in Y: go|=ask(Y-{y})
        for a,b in zip([first,*sorted(Y)],[*sorted(Y),K-1]):
            if b-a>1: go|=ask(Y|{(a+b)//2})
    return x,v,len(seen)
def rule(c,x):
    """is x a state last schedule? from the times alone"""
    return all(t==c.K or ((c.born<=t).any() and (x[2][c.born<=t]<=t).all()) for t in x[0])
def slast(c,tl=120):
    """SL*: best of the program, JLg, JLp -> schedule, info"""
    x,i=program(c,True,tl);g=np.argsort(c.cs[:,0]/c.B);C=dict(program=x,JLg=Q.queue(c,Q.ranked([4,3,'g'],g)),JLp=Q.kvprice(c,g));C={k:v for k,v in C.items() if v is not None and rule(c,v)};k=min(C,key=lambda q:c.cost(C[q]));x=C[k];v=c.cost(x)
    if v>0 and 1-i['bound']/v>1e-3:
        z,w,n=improve(c,x,tl/2)
        if w<v*(1-1e-6): x,v,k=z,w,f'{k} + search over {n} sets of drop tokens'
    return x,dict(i,cost=v,by=k,gap=1-i['bound']/v if v>0 else 0.)
def both(c,tl=120):
    """solve2, kept in the folder $S164_KEEP when that is set, under the case's own numbers: a call cut off at the 15 minutes goes on where it was"""
    D=os.environ.get('S164_KEEP')
    if not D: return solve2(c,tl)
    q=os.path.join(D,hashlib.sha256(b''.join(np.ascontiguousarray(v,float).tobytes() for v in(c.cs,c.ck,c.need,c.B,c.born,c.n,[c.K,c.M,tl]))).hexdigest()[:24]+'.pkl')
    if not os.path.exists(q):
        os.makedirs(D,exist_ok=True);r=solve2(c,tl);pickle.dump(r,open(f'{q}.{os.getpid()}','wb'));os.replace(f'{q}.{os.getpid()}',q)
    return pickle.load(open(q,'rb'))
def solve2(c,tl):
    """exact and SL*; SL* is allowed to the exact program, so it wins where the solver's clock left exact behind"""
    x,i=program(c,False,tl);z,j=slast(c,tl)
    if x is None or i['cost']>j['cost']: x=z;i=dict(i,cost=j['cost'],gap=1-i['bound']/j['cost'] if j['cost']>0 else 0.)
    return x,i,z,j
def downs(c,x,U):
    """[(group, token, blocks at 4, 3, 2 bit after the event)] in time"""
    w=lambda k:(int(((x[1]>k)&(c.born<=k)).sum()),int(((x[1]<=k)&(x[2]>k)).sum()),int((x[2]<=k).sum()));return [(U['groups'][i]['name'],int(c.n[t]),*w(t)) for i,t in sorted(enumerate(x[0]),key=lambda q:q[1]) if t<c.K]
def one(a):
    f,k,p,s,tl=a;P=PR.prices(np.load(f)) if f else Q.synthetic(0);H=Q.LIM[k];M=int(Q.cap(p,H)*(1+s));U=F.units();M8=Q.mk8()
    try: c=Q.Case(PR.Price(P,p,PR.surv(k,H)),p,H,M)
    except ValueError as e: return f' {k:3} {p:5} {s:.2f} | {e}',None
    if c.need.max()<=0: return f' {k:3} {p:5} {s:.2f} | nothing has to go down under this cap',None
    x,i,z,j=both(c,tl);assert rule(c,z);T={q:Q.verify(c,v,U,M8) for q,v in(('exact',x),('SL*',z))};g=np.argsort(c.cs[:,0]/c.B);v=dict(exact=i['cost'],**{'SL*':j['cost']},JLg=c.cost(Q.queue(c,Q.ranked([4,3,'g'],g))),JLp=c.cost(Q.kvprice(c,g)),JK=c.cost(Q.queue(c,Q.ranked([4,'all',3]))),greedy=c.cost(Q.greedy(c)),free=c.cost(Q.nohorizon(c,c.A)))
    d,e=downs(c,x,U),downs(c,z,U);op=[q for q in d if q[2]+q[3]];gain=1-v['exact']/v['SL*'] if v['SL*']>0 else 0.;sure=1-v['exact']/j['bound'] if j['bound']>0 else -9.;say=lambda D:', '.join(f'{a}@{n} ({b}/{h}/{t})' for a,n,b,h,t in D) or 'none';fk=lambda q:'-' if min(q[1].min(),q[2].min())>=c.K else int(c.n[min(q[1].min(),q[2].min())])
    t=f" {k:3} {p:5} {s:.2f} | exact {v['exact']:.4g} (gap {i['gap']:.0e})  SL* {v['SL*']:.4g} (gap {j['gap']:.0e}, {j['by']})  exact lower by {100*gain:.1f} %, certain {100*max(sure,0):.1f} %, {v['SL*']-v['exact']:.3g} nats | over exact, %: "+' '.join(f"{q} {100*(v[q]/v['exact']-1):.1f}" for q in('JLg','JLp','JK','greedy','free'))
    t+=f"\n     exact: first KV cut {fk(x)}, {len(op)} of {len(d)} groups go down while a stored block still can: {say(d)}\n     SL*:   first KV cut {fk(z)}: {say(e)}";return t,dict(cls=k,prompt=p,slack=s,cap=M,limit=H,cost=v,gap=dict(exact=i['gap'],sl=j['gap']),bound=dict(exact=i['bound'],sl=j['bound']),gain=gain,certain=sure,open_downs=len(op),downs=dict(exact=d,sl=e),table=T,tab={q:F.to158(y,p,p+H) for q,y in T.items()})
def grid(f,names,tl,jobs,out):
    C=[g for g in GRID if g[0] in names];J=[];print('prices',f,'| last widths','A2' if A2 else 'HX1017','| FORECAST, plain sums of prices. group@cached tokens (stored blocks at 4/3/2 bit after it). class prompt slack',flush=True)
    with mp.get_context('fork').Pool(jobs) as q:
        for t,j in q.imap(one,[(f,*c,tl) for c in C],1): print(t,flush=True);j and J.append(j)
    for k in names: print(f'MAP {k}, exact below SL*, % (certain %), nats; slack '+'  '.join(f'{s:>16}' for s in(0.,.1,.2,.4)));[print(f'  prompt {p:5}   '+'  '.join(next((f"{100*j['gain']:.1f} ({100*max(j['certain'],0):.1f}) {j['cost']['SL*']-j['cost']['exact']:.2g}" for j in J if (j['cls'],j['prompt'],j['slack'])==(k,p,s)),'-').rjust(16) for s in(0.,.1,.2,.4))) for p in(60,1024,4096)]
    if out: json.dump(J,open(out+'.new','w'));os.replace(out+'.new',out)
# ---------------------------------------------------------------- replay
def plans(a):
    P,p,s,tl,full=a;A=PR.Price(P,p,PR.surv(H=8192,scale=12288));c=Q.Case(A,p,F.L,int(MK.M.cap(p,F.L)*(1+s)));x,i,z,j=both(c,tl);o={'SEARCH':x,'SL*':z};g=np.argsort(c.cs[:,0]/c.B)
    if full: o.update(JLg=Q.queue(c,Q.ranked([4,3,'g'],g)),JK=Q.queue(c,Q.ranked([4,'all',3])),GREEDY=Q.greedy(c),NOHORIZON=Q.nohorizon(c,A))
    return c,o,i,j
def spec(P,put,out,tl,jobs):
    U=F.units();M8=Q.mk8();Z=F.design();T={r:sorted([z[0] for z in Z if z[1]==r],key=lambda x:len(x['prompt_ids'])) for r in('test','fit')};W=PR.surv(H=8192,scale=12288);n=lambda x:len(x['prompt_ids'])
    with mp.get_context('fork').Pool(jobs) as q:
        fp=sorted({n(x) for x in T['fit']});R=dict(zip([(s,p) for s in(0.,*SLACK) for p in fp],q.map(plans,[(P,p,s,tl,False) for s in(0.,*SLACK) for p in fp],1)));V={s:np.mean([[R[s,n(x)][k]['cost'] for k in(2,3)] for x in T['fit']],0) for s in(0.,*SLACK)};B=max(SLACK,key=lambda s:V[s][1]-V[s][0])
        print('forecast on the 16 fit prompts, nats a text, slack: SEARCH, SL*, difference, %');[print(f'  {s:.2f}: {a:.3f} {b:.3f} {b-a:.3f} {100*(1-a/b):.1f}'+(' <- cap B' if s==B else '')) for s,(a,b) in V.items()]
        J=[(x,s) for x in T['test'] for s in(0.,B)];K=dict(zip([(x['group'],s) for x,s in J],q.map(plans,[(P,n(x),s,tl,True) for x,s in J],1)))
    FC={};by={};G=[];df=[];N=[]
    def rows(x):
        p=n(x);r=[MK.row(x,'R',F.L,F.FAR)];r[0]['meta']['role']='test'
        for nm,s in(('A',0.),('B',B)):
            c,o,i,j=K[x['group'],s];G.append((i['gap'],j['gap']));assert rule(c,o['SL*']);tb={}
            for a in ARM:
                Q.verify(c,o[a],U,M8);t=[e for e in c.table(o[a],U) if e[0]<=F.L];y=MK.row(x,'R',F.L,F.FAR,'Tab',a+'.'+nm);b,_=F.ledger(t,p,F.L,U);assert b.max()<=c.M;w=W[1:len(b)+1];tb[a]=F.to158(t,p,F.L);y['meta'].update(M=c.M,tab=tb[a],role='test',cap=nm,slack=s,forecast=float(c.cost(o[a])/W.sum()));r.append(y);FC.setdefault((nm,a),[]).append(y['meta']['forecast']);by.setdefault((nm,a),[]).append((b*w).sum()/w.sum())
            df.append((nm,tb['SEARCH']!=tb['SL*'],len([q for q in downs(c,o['SEARCH'],U) if q[1]<=F.L and q[2]+q[3]])))
        return r
    for k in range(0,16,3): r=[y for x in T['test'][k:k+3] for y in rows(x)];put(f'f158L_{k//3:02d}',r);N.append(len(r))
    print('forecast damage x 1,000 a token and mean MB in use, weighted by S:');[print(f'  cap {c} {a:9} {1e3*np.mean(v):.3f}  {np.mean(by[c,a])/1e6:.2f} MB   SEARCH over it {np.mean(FC[c,"SEARCH"])/np.mean(v):.3f}') for (c,a),v in FC.items()]
    print('texts whose SEARCH and SL* tables differ inside the text',{c:sum(d for q,d,_ in df if q==c) for c in'AB'},'; groups SEARCH sends down while a stored block still can, a text',{c:[m for q,_,m in df if q==c] for c in'AB'},'; largest gaps of the two programs',[f'{max(g):.0e}' for g in zip(*G)]);print('rows a part',N)
    json.dump(dict(B=B,choice={str(s):v.tolist() for s,v in V.items()},forecast={f'{a}.{c}':v for (c,a),v in FC.items()}),open(out,'w'))
# ---------------------------------------------------------------- test
def brute(c):
    """all state last schedules, forward over the grid (= solve158.brute with the rule)"""
    import itertools;S={((0,)*c.G,()):0.}
    for k in range(c.K):
        N={};nw=int((c.born==k).sum())
        for (g,w),v in S.items():
            w=w+(4,)*nw
            for w2 in itertools.product(*[range(2,q+1) for q in w]):
                e=v+sum((c.ck[b,0,k] if w[b]==4 and q<4 else 0)+(c.ck[b,1,k] if w[b]>2 and q==2 else 0) for b,q in enumerate(w2));fr=sum((q<4)*Q.D3+(q<3)*Q.D2 for q in w2)
                for g2 in itertools.product(*[(1,) if q or not(w2 and max(w2)==2) and q else (0,1) if w2 and max(w2)==2 else (0,) for q in g]):
                    if fr+sum(c.B[i] for i in range(c.G) if g2[i])<c.need[k]-1e-6: continue
                    a=e+sum(c.cs[i,k] for i in range(c.G) if g2[i]>g[i])
                    if a<N.get((g2,w2),1e99): N[g2,w2]=a
        S=N
    return min(S.values()) if S else None
def test():
    r=np.random.default_rng(1);n=d=0;far=[]
    while n<60:
        G=int(r.integers(1,4));p=int(r.choice([60,300,520]));H=int(r.integers(4,7))*128;t=Q.Toy(r,G,p,H);nb=F.blk(p+H)
        if nb>5: continue
        try: c=Q.Case(t,p,H,Q.UB+Q.WIN+nb*Q.HB[4]-r.uniform(.3,.98)*(t.B.sum()+nb*(Q.D3+Q.D2)))
        except ValueError: continue
        b=brute(c);x,i=program(c,True)
        if b is None: assert x is None;continue
        y,j=program(c,False);e=Q.exact(c)[1]['cost'];assert abs(i['cost']-b)<1e-7*max(b,1) and rule(c,x) and abs(j['cost']-e)<1e-7*max(e,1) and e<=b+1e-9 and slast(c)[1]['cost']>=b-1e-7*max(b,1),(i['cost'],b,j['cost'],e);d+=b>e*(1+1e-6);n+=1;w,l=fixed(c,{int(t) for t in x[0] if t<c.K});assert rule(c,w) and abs(l['cost']-b)<2e-4*max(b,1);w,l,_=improve(c,Q.queue(c,Q.ranked([4,3,'g'],list(range(c.G)))),5);assert rule(c,w) and l>=b-1e-7*max(b,1);far.append(l/b-1 if b>1e-9 else 0)
    print(n,'small cases: SL* = brute force over all state last schedules, program without the rule = solve158.exact PASS; exact strictly below SL* in',d,'; local search alone from JLg over the optimum, median and largest %',np.round([100*np.median(far),100*max(far)],2).tolist());assert 5<d<60
    U=F.units();P=Q.synthetic(0)
    for nm,a,b in(('state 60 times dearer',60,1),('as given',1,1)):
        c=Q.Case(PR.Price(dict(P,pool=P['pool']*a,st=P['st']*a),57,PR.surv('N4',5120)),57,5120,Q.cap(57,5120));x,i,z,j=both(c,60);assert rule(c,z) and i['cost']<=j['cost']*(1+1e-6)
        for v in(x,z): Q.verify(c,v,U,Q.mk8())
        print(f" N4, {nm}: exact {i['cost']:.4g} (gap {i['gap']:.0e}) SL* {j['cost']:.4g} (gap {j['gap']:.0e}, {j['seconds']:.0f} s), exact itself state last: {rule(c,x)}",flush=True)
    print('sl164 TEST PASS','(A2)' if A2 else '')
if __name__=='__main__':
    v=sys.argv[1:];g=lambda k,d:v[v.index(k)+1] if k in v else d;f=g('--price',PR.OUT);f=None if f=='none' else f;J=int(g('--jobs',8));tl=float(g('--tl',120))
    if v[0]=='test': test()
    elif v[0]=='grid': grid(f,g('--cases','N8,N4,N16').split(','),tl,J,g('--out',None))
    else:
        assert v[0]=='spec' and not A2;D=g('--out',F.R);put=lambda n,r:(json.dump(dict(MK.Z.head(),rows=r),open(os.path.join(D,n+'.json'),'w')),print(n,len(r),'rows'));spec(PR.prices(np.load(f)),put,os.path.join(D,'sched164.json'),tl,J)
