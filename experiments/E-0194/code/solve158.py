"""solve158.py (host: numpy + scipy 1.13 milp / HiGHS): step 158, WHEN does each state group and each KV block go down. Prices: price159.py (Price); ledger, table format, converter: forks158.py
  test                      synthetic prices, small cases: integer program = brute force over all schedules; evaluator = the solver's own sum; hand orders = mk158.copy byte for byte
  report [--price F] [--out J] [--bytime] [--cases a,b] [--tl S]    all CASES: exact, greedy, baselines, reversals; J = the tables (own format and joint158's)
  one CLASS PROMPT SLACK [--price F]                         one case, prints the table
PROBLEM. Grid = the tokens at which a KV block is finished (multiples of 128) and the prompt's end. Bytes change only there, so bytes <= cap at every grid token = at every token. State group i: one lowering time or never. Block b, born at grid token k_b: lowered 4 > 3 and 3 > 2 at two times k_b <= t3 <= t2, or never;
 a cut at the birth token IS the choice of the width it enters at. Minimise sum of C_i(t_i) + C_b3(t3) + C_b2(t2), C = damage still to come weighted by the chance that the text still runs (plain sum over units). Binary z[unit, k] = is down at k, z[k] <= z[k + 1], second cut <= first cut; cost sum_k z[k] (C(k) - C(k + 1)), so only
 sum_units freed(k) >= need(k) couples the units: solved by HiGHS to a relative gap of 1e-6, or to what --tl seconds a case give (N8: 1e-3 in 60 s), told with its gap.
ONLINE RULE 'greedy': a block comes in at 4 bit; while bytes > cap the unit with the least C(now) / freed byte goes down (needs the table of C only, no look ahead; it cannot see that waiting makes some units much cheaper than others)
RULE 'isolated' = greedy with the isolated score of price158 (same curves and KV ages, no knowledge of the text left) in place of C
BASELINES, all lowered as late as the cap allows: JL = STATE LAST (KV to 3, KV to 2, state) | JK (KV to 3, state, KV to 2) | JS (state, KV to 3, KV to 2), oldest block first, the state ALL AT ONCE as in the arms run; JLg, JKg = the same with the groups one by one, cheapest C / byte at the prompt's end first |
 free = one fixed ranking without horizon (price159.Price.free) | random = mean and range of 20 random orders
REVERSAL = a state group lowered at t while a KV cut of the same case comes later: 'before 3' = a later 4 > 3 cut (JK never does that), 'before 2' = a later 3 > 2 cut (STATE LAST never does that)
WHERE STATE LAST IS RIGHT (amendment 18:02): one line a case, and a map cap x prompt over GRID at the end. 'state last' = no group goes down before a later KV cut, or the best state last order (JLg, or JLp = the same with the KV blocks by price too) is within .1 % + the solver's gap of the exact plan; else DEPARTS, with the first token, the share of the state's bytes that go down before the last KV cut,
 and the gain over the better of JLg / JLp; the gain over JLg alone also holds the choice of KV blocks. The map is a forecast from the prices, not a measurement
CAPS. mk140.cap(prompt, limit) = the lowest plan at the last token + 32,768 B: no cap can be tighter and still reach the limit. So 'tighter' = binding EARLIER: long prompts (KV large before the first token), and looser caps, where not all units have to go"""
import os,sys,json,time,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import forks158 as F,price159 as PR
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import coo_matrix
blk,HB,WIN,UB,PB=F.blk,F.HB,F.WIN,F.UB,F.PB;D3,D2=HB[4]-HB[3],HB[3]-HB[2];LIM=dict(N4=5120,N8=12288,N16=24576);cap=F.MK.M.cap
class Case:
    """times k = 0 .. K - 1 at tokens s.n; cost cs[group, k], ck[block, cut, k] (inf before birth); s.B bytes of a group"""
    def __init__(s,A,p,H,M,U=None):
        s.A,s.p,s.H,s.M=A,p,H,M;s.n=np.array([p]+F.grid(p,p+H));s.K=len(s.n);s.nb=blk(p+H);s.B=np.asarray(A.B,float);s.G=len(s.B);n0=blk(p);s.born=np.array([0]*n0+list(range(1,s.nb-n0+1)));assert len(s.born)==s.nb and s.K==s.nb-n0+1
        s.cs=np.array([A.state(n) for n in s.n]).T.copy();s.ck=np.full((s.nb,2,s.K),np.inf)
        for k,n in enumerate(s.n):
            for b in range(blk(n)): s.ck[b,:,k]=A.kv(n,b)
        s.top=np.array([UB+WIN+blk(n)*HB[4] for n in s.n],float);s.need=s.top-M      # bytes that must have been freed at k
        if s.need[-1]>s.B.sum()+s.nb*(D3+D2) or any(s.need[k]>s.B.sum()+blk(n)*(D3+D2) for k,n in enumerate(s.n)): raise ValueError('no schedule fits')
    def freed(s,x):
        """x = (ts [group], t3 [block], t2 [block]), K = never -> bytes freed at each k"""
        k=np.arange(s.K);return sum(((t[:,None]<=k)*b).sum(0) for t,b in((x[0],s.B[:,None]),(x[1],D3),(x[2],D2)))
    def cost(s,x,parts=False):
        ts,t3,t2=x;assert (t3>=s.born).all() and (t2>=t3).all() and (s.freed(x)>=s.need-1e-6).all(),'schedule breaks a rule or the cap';g=lambda c,t:np.append(c,0)[t]
        a=sum(g(s.cs[i],t) for i,t in enumerate(ts));b=sum(g(s.ck[i,0],t) for i,t in enumerate(t3)),sum(g(s.ck[i,1],t) for i,t in enumerate(t2));return (a,*b) if parts else a+sum(b)
    def table(s,x,U):
        """own format; a cut at birth for all blocks of a run of births is a birth width"""
        ts,t3,t2=x;T=[[int(s.n[t]),'S',U['groups'][i]['heads']] for i,t in enumerate(ts) if t<s.K];ph=4;n0=blk(s.p)
        for b in range(s.nb):
            k=s.born[b];w=4-(t3[b]==k)-(t2[b]==k)
            if b>=n0 and w!=ph: T.append([int(s.n[k]),'N',int(w)]);ph=w
            if b<n0 and w<4: T.append([int(s.n[0]),'K',b,int(w)])
            if t3[b]==t2[b]: q=[(t2[b],2)]
            else: q=[(t3[b],3),(t2[b],2)]
            T+=[[int(s.n[t]),'K',b,v] for t,v in q if k<t<s.K]
        return F.order(T)
    def reversals(s,x):
        """groups lowered before a further cut: [(group, token, later 4 > 3 cuts, later 3 > 2 cuts)]"""
        return [(i,int(s.n[t]),int(((x[1]>t)&(x[1]<s.K)).sum()),int(((x[2]>t)&(x[2]<s.K)).sum())) for i,t in enumerate(x[0]) if t<s.K]
def exact(c,tl=120,gap=1e-6):
    K=c.K;V=[];cost=[];I=[]      # columns: one block of consecutive k a unit
    def add(q,first,b): o=len(cost);d=q[first:]-np.append(q[first+1:],0);cost.extend(d);V.append((o,first,K-first,b));I.append(o);return len(V)-1
    s=[add(c.cs[i],0,c.B[i]) for i in range(c.G)];k3=[add(c.ck[b,0],c.born[b],D3) for b in range(c.nb)];k2=[add(c.ck[b,1],c.born[b],D2) for b in range(c.nb)];N=len(cost);R=[];lo=[];r=0
    for o,f,m,b in V: j=np.arange(m-1);R+=[(r+j,o+j+1,np.ones(m-1)),(r+j,o+j,-np.ones(m-1))];lo+=[0]*(m-1);r+=m-1
    for a,b in zip(k3,k2): j=np.arange(V[a][2]);R+=[(r+j,V[a][0]+j,np.ones(len(j))),(r+j,V[b][0]+j,-np.ones(len(j)))];lo+=[0]*len(j);r+=len(j)
    row={k:r+i for i,k in enumerate(np.nonzero(c.need>0)[0])};u=HB[4]-HB[3]
    for o,f,m,b in V: j=[k for k in range(f,K) if k in row];R.append((np.array([row[k] for k in j],int),np.array([o+k-f for k in j],int),np.full(len(j),b/u)))
    lo+=[c.need[k]/u-1e-9 for k in row];r+=len(row);A=coo_matrix((np.concatenate([x[2] for x in R]),(np.concatenate([x[0] for x in R]),np.concatenate([x[1] for x in R]))),(r,N)).tocsr();z=np.array(cost);sc=max(abs(z).max(),1e-30);t=time.time()
    o=milp(z/sc,constraints=LinearConstraint(A,lo,np.inf),integrality=np.ones(N),bounds=Bounds(0,1),options=dict(time_limit=tl,mip_rel_gap=gap))
    if o.x is None: raise RuntimeError(o.message)
    g=lambda j:(lambda v:v[1]+int(np.argmax(o.x[v[0]:v[0]+v[2]]>.5)) if o.x[v[0]:v[0]+v[2]].max()>.5 else K)(V[j]);x=tuple(np.array([g(j) for j in q]) for q in(s,k3,k2));v=c.cost(x);assert abs(v-o.fun*sc)<=1e-6*max(v,1e-30)+1e-12*sc,(v,o.fun*sc);return x,dict(cost=v,bound=o.mip_dual_bound*sc,gap=o.mip_gap,seconds=time.time()-t,columns=N)
def queue(c,pick,enter=True,need=None):
    """a block comes in; while the cap is broken pick(k, open) names what goes down: ('s', i), ('all',) or ('k', b). open = (groups still up, widths of the blocks). enter: once a lowering leaves no 4-bit block, new ones are born at 3 (rule of JK)"""
    need=c.need if need is None else np.maximum(need,c.need);ts=np.full(c.G,c.K);t3=np.full(c.nb,c.K);t2=t3.copy();w=[];ph=4;fr=0.
    for k in range(c.K):
        for b in np.nonzero(c.born==k)[0]:
            w.append(ph)
            if ph==3: t3[b]=k;fr+=D3
        cut=False
        while fr<need[k]-1e-6:
            u=pick(k,np.nonzero(ts==c.K)[0],w)
            if u[0]=='all': i=np.nonzero(ts==c.K)[0];fr+=c.B[i].sum();ts[i]=k
            elif u[0]=='s': ts[u[1]]=k;fr+=c.B[u[1]]
            else:
                b=u[1];cut=True
                if w[b]==4: t3[b]=k;fr+=D3
                else: t2[b]=k;fr+=D2
                w[b]-=1
        if enter and cut and 4 not in w: ph=3
    return ts,t3,t2
def ranked(seq,groups=None):
    """fixed order of ('all'), ('g'), (4), (3) = blocks at that width, oldest first"""
    def pick(k,up,w):
        for q in seq:
            if q in(3,4) and q in w: return 'k',w.index(q)
            if q=='all' and len(up): return 'all',
            if q=='g' and len(up): return 's',next(i for i in groups if i in up)
        raise ValueError('nothing left')
    return pick
def kvprice(c,g):
    """KV to 3, KV to 2, groups; inside a stage the block with the least C now"""
    def pick(k,up,w):
        for q in(4,3):
            b=[i for i,v in enumerate(w) if v==q]
            if b: return 'k',min(b,key=lambda i:c.ck[i,4-q,k])
        return 's',next(i for i in g if i in up)
    return queue(c,pick)
def greedy(c,by=None):
    """by = a Case of the same problem whose costs give the ranking (isolated score)"""
    q=by or c
    def pick(k,up,w):
        o=[(q.cs[i,k]/c.B[i],('s',i)) for i in up]+[(q.ck[b,0,k]/D3 if v==4 else q.ck[b,1,k]/D2,('k',b)) for b,v in enumerate(w) if v>2];return min(o,key=lambda v:v[0])[1]
    return queue(c,pick,False)
def nohorizon(c,A):
    fs,fk=A.free()
    def pick(k,up,w):
        o=[(fs[i],('s',i)) for i in up]
        for b,v in enumerate(w):      # age of the block at this moment, bands in relative place as in the forks
            if v>2: j=min(3,int(4*(1-(b+1)/len(w)))) if len(w)>1 else 0;o.append((fk[4-v,j],('k',b)))
        return min(o,key=lambda v:v[0])[1]
    return queue(c,pick,False)
def rand(c,seed,need=None):
    r=np.random.default_rng(seed)
    def pick(k,up,w): o=[('s',i) for i in up]+[('k',b) for b,v in enumerate(w) if v>2];return o[r.integers(len(o))]
    return queue(c,pick,False,need)
def signed(c,x,P,rho):
    """the same schedule under the signed form: damage at each token = sum_ij rho_ij sqrt(d_i d_j), rho = correlation of the 23 fork units (price158: constant over delay; two pairs of one age stand at the mean between ages). Every 32nd token"""
    A=c.A;U=[];b_=lambda n,b:min(3,int(4*(1-(b+1)/max(blk(n),1))))
    for i,t in enumerate(x[0]): t<c.K and U.append((c.n[t],i,np.maximum(np.tensordot(A.tw(c.n[t]),A.P['st'],1) if A.by else A.P['pool'],0)[i]))
    for q,T in enumerate(x[1:]):
        for b,t in enumerate(T): t<c.K and U.append((c.n[t],15+4*q+b_(c.n[t],b),A.kvd(c.n[t],c.n[t]-128*(b+1))[q]))
    s=np.arange(0,c.H,32);S=A.S[s];n=np.array([u[0] for u in U]);j=[u[1] for u in U];d=np.zeros((len(U),len(s)))
    for a,u in enumerate(U): v=s+c.p-u[0];m=v>=1;d[a,m]=A.A[v[m]-1]@u[2]
    R=rho.copy();kv=range(15,23);off=[(a,b) for a in kv for b in kv if a!=b];np.fill_diagonal(R,1);M=R[np.ix_(j,j)];same=np.array(j)[:,None]==np.array(j)[None];M[same]=np.mean([R[a,b] for a,b in off]);np.fill_diagonal(M,1);q=np.sqrt(d);return 32*float(((M@q)*q).sum(0).clip(0)@S)
def solve(A,p,H,M,tl=120,seeds=20):
    c=Case(A,p,H,M);X,info=exact(c,tl);g=np.argsort(c.cs[:,0]/c.B);o=dict(exact=X,greedy=greedy(c),JL=queue(c,ranked([4,3,'all'])),JK=queue(c,ranked([4,'all',3])),JS=queue(c,ranked(['all',4,3])),JLg=queue(c,ranked([4,3,'g'],g)),JKg=queue(c,ranked([4,'g',3],g)),free=nohorizon(c,A),JLp=kvprice(c,g),isolated=greedy(c,Case(PR.Price(A.P,p,A.S,A.by,True),p,H,M)));o.update({f'random{i}':rand(c,i) for i in range(seeds)});return c,o,{k:c.cost(v) for k,v in o.items()},info
def verify(c,x,U,M8=None):
    """bytes at EVERY token by the ledger of forks158 (and by mk158.walk) -> table"""
    T=c.table(x,U);b,w=F.ledger(T,c.p,c.p+c.H,U);assert (b<=c.M).all(),'over the cap';f=c.top-c.freed(x)
    for k,n in enumerate(c.n): assert n==c.p or b[n-c.p-1]==f[k],(n,b[n-c.p-1],f[k])
    if M8: V=M8.walk({n:v for n,v in F.to158(T,c.p,c.p+c.H)},c.p,c.p+c.H);assert [V[n][1] for n in range(c.p+1,c.p+c.H+1)]==b.tolist()
    return T
def cases(names=None):
    o=[]
    for k,H in LIM.items():
        q=np.percentile(PR.LENS[k]['prompt'],(10,50,90)).astype(int);o+=[(k,int(p),0.) for p in q]
    o+=[('N8',2048,0.),('N8',4096,0.),('N8',8192,0.),('N4',4096,0.),('N4',8192,0.)]+[(k,60,s) for k in('N4','N8') for s in(.05,.15,.3)];return [c for c in o if names is None or c[0] in names]
GRID=[(k,p,s) for k in('N8','N4') for p in(60,1024,4096,8192) for s in(0.,.02,.05,.1,.2,.4)]
def departs(c,o,v,gap):
    """-> (departs?, first token, share of state bytes before the last KV cut, gain over the better state last order, over JLg)"""
    ts,t3,t2=o['exact'];k=np.concatenate([t3,t2]);k=k[k<c.K];m=ts<(k.max() if len(k) else -1);b=min(v['JLg'],v['JLp']);g=1-v['exact']/b if b>0 else 0.;return bool(m.any() and g>1e-3+gap),int(c.n[ts[m].min()]) if m.any() else -1,float(c.B[m].sum()/c.B.sum()),float(g),float(1-v['exact']/v['JLg']) if v['JLg']>0 else 0.
def mk8():
    try: import mk158 as M8;return M8
    except Exception as e: print('mk158.py not usable now:',repr(e)[:120])
def onecase(a):
    f,k,p,s,bytime,tl=a;z=np.load(f);P=PR.prices(z);U=F.units();rho=z['corr'];M8=mk8();H=LIM[k];M=int(cap(p,H)*(1+s));A=PR.Price(P,p,PR.surv(k,H),bytime)
    try: c,o,v,i=solve(A,p,H,M,tl)
    except (ValueError,RuntimeError) as e: return f' {k:3} {p:5} {s:.2f} | not solved: {e}',None
    e=v['exact']
    if e<=0: return f' {k:3} {p:5} {s:.2f} | nothing has to go down under this cap',None
    d=lambda q:100*(v[q]/e-1);r=[d(q) for q in v if q.startswith('random')];sg={q:signed(c,o[q],P,rho) for q in('exact','greedy','JK','JL')};R=c.reversals(o['exact']);verify(c,o['exact'],U,M8);verify(c,o['greedy'],U,M8);D=departs(c,o,v,i['gap'])
    t=f" {k:3} {p:5} {s:.2f} | {e:8.4g} ({i['gap']:.0e}, {i['seconds']:.0f}) | {d('greedy'):6.1f} {d('JK'):6.1f} {d('JL'):6.1f} {d('JS'):6.1f} {d('JKg'):6.1f} {d('JLg'):6.1f} {d('free'):6.1f} {d('isolated'):6.1f} {np.mean(r):6.1f} [{min(r):.0f}, {max(r):.0f}] | "+' '.join(f"{100*(sg[q]/sg['exact']-1):6.1f}" for q in('greedy','JK','JL'))+f' | {sum(q[2]>0 for q in R)} / {sum(q[3]>0 for q in R)}'
    nv=int((o['exact'][0]==c.K).sum());t+=f"\n     {'DEPARTS from state last at '+str(D[1])+' cached' if D[0] else 'STATE LAST is right here'+(': no group ever goes down' if nv==c.G else '')}; {100*D[2]:.0f} % of the state's bytes go down before the last KV cut; gain over the best state last order {100*D[3]:.1f} %, over JLg {100*D[4]:.1f} %"
    t+='\n     reversals of the exact plan, group @ token (later 4>3, later 3>2 cuts): '+(', '.join(f"{U['groups'][a]['name']} @ {n} ({x}, {y})" for a,n,x,y in sorted(R,key=lambda q:q[1]) if x or y) or 'none')+f"; groups never lowered {nv}"
    J=dict(cls=k,prompt=p,slack=s,cap=M,limit=H,cost={q:float(x) for q,x in v.items()},gap=float(i['gap']),bound=float(i['bound']),reversals=R,departs=D,table={q:c.table(o[q],U) for q in('exact','greedy','JK','JL','JLg')});J['tab']={q:F.to158(x,p,p+H) for q,x in J['table'].items()};return t,J
def report(f,out,bytime,names,tl=60):
    import multiprocessing as mp
    print('cost in nats a text (sum over its tokens, weighted by S), prices',f,'; slack = share of the cap added to the least cap\n class prompt slack | exact (gap, s) | over exact, %: greedy  JK  JL  JS  JKg  JLg  no horizon  isolated  random [range] | signed form, over exact plan %: greedy JK JL | groups before a 4>3 cut / before a 3>2 cut of 15')
    C=list(dict.fromkeys(cases(names)+[g for g in GRID if names is None or g[0] in names]));J=[];n=min(len(os.sched_getaffinity(0)),16,max(len(C),1))
    with mp.get_context('fork').Pool(n) as q:
        for t,j in q.imap(onecase,[(f,*c,bytime,tl) for c in C],1): print(t,flush=True);j and J.append(j)
    g={(j['cls'],j['prompt'],j['slack']):j['departs'] for j in J}
    for k in('N8','N4'):
        S=sorted({s for a,_,s in GRID if a==k})
        if any(a==k for a,_,_ in g): print(f'MAP {k}, forecast from the prices: L = state last is right, else first token of departure (gain over the best state last order, %)\n  prompt | cap above the least: '+'  '.join(f'{100*s:>9.0f} %  ' for s in S));[print(f'  {p:6} | '+' '*22+'  '.join(f"{'-' if (k,p,s) not in g else 'L' if not g[k,p,s][0] else str(g[k,p,s][1])+f' ({100*g[k,p,s][3]:.1f})':>13}" for s in S)) for p in sorted({p for a,p,_ in GRID if a==k})]
    if out: json.dump(J,open(out+'.new','w'));os.replace(out+'.new',out)
# ---------------------------------------------------------------- tests
class Toy:
    def __init__(s,r,G,p,H):
        s.B=r.integers(1,4,G)*D3*.5+r.integers(0,9000,G);s.a=r.exponential(1,G);s.h=r.uniform(.2,3,G);s.k=r.exponential(1,(2,99));s.p,s.H=p,H
    def state(s,n): v=(s.p+s.H-n)/s.H;return s.a*max(v,0)**s.h
    def kv(s,n,b): v=max((s.p+s.H-n)/s.H,0);return s.k[:,b]*v*np.array([1,1.3])*(1+.3*np.sin(n/300+b))
def brute(c):
    """all schedules, forward over the grid; state = (groups down, width of every block)"""
    import itertools;Q={((0,)*c.G,()):0.}
    for k in range(c.K):
        N={};nw=int((c.born==k).sum())
        for (g,w),v in Q.items():
            w=w+(4,)*nw
            for g2 in itertools.product(*[(1,) if q else (0,1) for q in g]):
                a=v+sum(c.cs[i,k] for i in range(c.G) if g2[i]>g[i]);f=sum(c.B[i] for i in range(c.G) if g2[i])
                for w2 in itertools.product(*[range(2,q+1) for q in w]):
                    if f+sum((q<4)*D3+(q<3)*D2 for q in w2)<c.need[k]-1e-6: continue
                    e=a+sum((c.ck[b,0,k] if w[b]==4 and q<4 else 0)+(c.ck[b,1,k] if w[b]>2 and q==2 else 0) for b,q in enumerate(w2))
                    if e<N.get((g2,w2),1e99): N[g2,w2]=e
        Q=N
    return min(Q.values()) if Q else None
def test():
    r=np.random.default_rng(0);n=better=0;ga=[]
    while n<60:
        G=int(r.integers(1,4));p=int(r.choice([60,300,520]));H=int(r.integers(4,7))*128;t=Toy(r,G,p,H);nb=blk(p+H)
        if nb>5: continue
        M=UB+WIN+nb*HB[4]-r.uniform(.3,.98)*(t.B.sum()+nb*(D3+D2))
        try: c=Case(t,p,H,M)
        except ValueError: continue
        x,i=exact(c);b=brute(c);assert abs(i['cost']-b)<1e-7*max(b,1),(i['cost'],b);g=c.cost(greedy(c));assert g>=b-1e-9;ga.append(g/max(b,1e-12)-1 if b>1e-9 else 0);n+=1
    print(n,'small cases (1 to 3 groups, up to 5 blocks): integer program = brute force PASS; greedy over the optimum, median and largest %',np.round(100*np.array([np.median(ga),max(ga)]),1).tolist())
    U=F.units();M8=mk8();P=synthetic(0);k=0
    for p in(57,829,3000):
        for kl in('N4','N8'):
            H=LIM[kl];A=PR.Price(P,p,PR.surv(kl,H));c,o,v,i=solve(A,p,H,cap(p,H),60,3);k+=1
            for q in o: verify(c,o[q],U,M8 if q in('exact','greedy','JK') else None)
            assert all(v[q]>=v['exact']*(1-1e-5) for q in v),v
            if M8 and p<900:
                for q in('JK','JL','JS'): T=M8.walk(M8.copy(q,p,p+H,cap(p,H)),p,p+H);b,_=F.ledger(c.table(o[q],U),p,p+H,U);assert [T[n][1] for n in range(p+1,p+H+1)]==b.tolist(),q
            print(f' {kl} prompt {p}: exact {i["cost"]:.4g} gap {i["gap"]:.0e} in {i["seconds"]:.1f} s; no order is below it; bytes of all orders at every token PASS',flush=True)
    # known optimum, by hand: state free of charge -> all of it goes first; KV free of charge -> the state goes only when no KV cut is left
    for nm,a,b in(('state costs nothing',0,1),('KV costs nothing',1,0)):
        Q=dict(P,pool=P['pool']*a+1e-12,st=P['st']*a+1e-12,kv=P['kv']*b+1e-12);c,o,v,_=solve(PR.Price(Q,57,PR.surv()),57,12288,cap(57,12288),60,2);t=o['exact'];first=c.n[min(t[1].min(),t[2].min())];lb=np.array([c.n[k] if k<c.K else 1<<30 for k in t[0]])
        print(f' {nm}: exact {v["exact"]:.3g}, JS {v["JS"]:.3g}, JL {v["JL"]:.3g}; first KV cut {first}, groups lowered {lb.min()} to {lb.max()}');assert v['exact']<=(v['JS'] if a==0 else v['JL'])*(1+1e-6)
    print('solve158 TEST PASS')
def synthetic(seed=0):
    """price table straight from price158.truth, no records"""
    fs,fk,_,_=PR.truth(seed);W=lambda f:np.array([f(np.arange(a,b)).mean() for a,b in PR.WINS]);st=np.array([W(lambda u:fs(0,g,u)) for g in range(15)]);kv=np.array([[W(lambda u:fk(0,c,b,u)) for b in range(4)] for c in(0,1)]);return dict(iso=PR.iso([(1152,60),(4224,60)],PR.surv(H=8192,scale=12288)),pool=st,st=np.stack([st,st]),kv=np.stack([kv,kv]),ages=np.array([[128,384,640,900],[128,1400,2700,4000]],float),t=np.array([1150.,4250.]),bytes=np.array([g['bytes'] for g in F.units()['groups']],float))
if __name__=='__main__':
    v=sys.argv[1:];g=lambda k,d=None:v[v.index(k)+1] if k in v else d;f=g('--price',PR.OUT)
    if v[0]=='test': test()
    elif v[0]=='report': report(f,g('--out'),'--bytime' in v,g('--cases') and g('--cases').split(','),float(g('--tl',60)))
    elif v[0]=='one':
        z=np.load(f);k,p,s=v[1],int(v[2]),float(v[3]);A=PR.Price(PR.prices(z),p,PR.surv(k,LIM[k]),'--bytime' in v);c,o,w,i=solve(A,p,LIM[k],int(cap(p,LIM[k])*(1+s)));U=F.units();print({q:round(x,4) for q,x in w.items()},i);[print(e if e[1]!='S' else [e[0],'S',next(q['name'] for q in U['groups'] if q['heads']==e[2])]) for e in c.table(o['exact'],U)]
