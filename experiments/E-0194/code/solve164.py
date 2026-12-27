"""solve164.py (host or gs14; numpy, scipy): WHEN does each of the 128 KV cuts (64 units = one head's K or V, 4 > 3 and 3 > 2) and each of the ~758 state heads (8 bit > A2's width) go down. Prices: price164.py. No groups, no token position
PROBLEM  grid = prompt's end and every finished block. A KV cut holds for every stored block and every later one: at k it frees d x m(k) bytes, m = stored blocks, whenever it was taken; a state head frees its bytes. Bytes <= cap at every grid token. Minimise sum of C_x(t_x), second cut of a unit not before its first
EXACT    linear program on heads sorted by price inside a width and joined in chunks (order inside a width is optimal: same bytes, C falls with time) -> multipliers of the cap at every token -> LOWER BOUND = Lagrangian over the ~886 SINGLE units with these multipliers (valid for the true problem) -> schedule = every unit's best time,
         then units pulled forward where the cap is broken and pushed back where there is room, single units. The gap told = schedule over bound
PLANS    exact | greedy (online: least C now / byte freed now) | fixed (one ranking, C at 4,224 tokens / bytes there, no time) | SL state last, exact: a head may go only when all KV is at 2 bit. The first token where all KV at 2 bit is not enough splits it: KV alone before, state alone after, both solved as above
         KVO  KV only, all heads at A2 from the prompt's end (its cost = KV + state)      JK  all KV to 3, all heads, all KV to 2, each as late as the cap allows     JL all KV to 3, to 2, all heads (a whole memory at once: large steps, much room left)
         JKu  JK unit by unit, cheapest first inside a stage: the fair fixed order     VK  V to 2, then K to 2, then heads, unit by unit
SLACK LEFT = cap - bytes, mean over the tokens after the first cut
  report [--cases N16,N8,N4] [--kk 1,.5,2] [--tl S] [--jobs N] [--out J] [--timed]  |  test
TABLE    [[n, {"s": [[x ..]], "l": [["K"|"V", layer, head, width] ..]}] ..]  (driver of step 164; a unit that goes to 2 in one event gets one entry)"""
import os,sys,json,time
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,multiprocessing as mp
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import price164 as P4
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
F,PR=P4.F,P4.PR;blk,WIN,UB=F.blk,F.WIN,F.UB;LIM=dict(N4=5120,N8=12288,N16=24576);cap=F.MK.M.cap;D3=np.full(64,4096.);D2=np.repeat([13312.-9472,13312.-9216],32);B4=64*17408;assert B4==F.HB[4] and B4-D3.sum()==F.HB[3] and B4-D3.sum()-D2.sum()==F.HB[2]
class Case:
    """units 0..U-1: heads x (ids), then 64 first cuts, 64 second; C [unit, k], sv [unit, k] bytes freed at k once down"""
    def __init__(s,A,p,H,M,w):
        s.p,s.H,s.M=p,H,M;s.n=np.array([p]+F.grid(p,p+H));s.K=len(s.n);s.m=np.array([blk(n) for n in s.n]);f=np.array([F.cost(8)-F.cost(int(v)) for v in w],float);s.x=np.nonzero(f)[0];s.B=f[s.x];s.w=np.asarray(w)[s.x];s.S=len(s.x)
        s.C=np.concatenate([np.array([A.st(n)[s.x] for n in s.n]).T,np.array([A.kv(n)[:,0] for n in s.n]).T,np.array([A.kv(n)[:,1] for n in s.n]).T]);s.sv=np.concatenate([np.repeat(s.B[:,None],s.K,1),D3[:,None]*s.m,D2[:,None]*s.m]);s.need=UB+WIN+s.m*B4-M;s.U=len(s.C);s.a=slice(s.S,s.S+64);s.b=slice(s.S+64,s.S+128)
        if (s.sv.sum(0)<s.need-1e-6).any(): raise ValueError('no schedule fits')
    def freed(s,t): return (s.sv*(t[:,None]<=np.arange(s.K))).sum(0)
    def cost(s,t,parts=False):
        assert (t[s.b]>=t[s.a]).all() and (s.freed(t)>=s.need-1e-6).all(),'breaks the order of the cuts or the cap';c=np.append(s.C,np.zeros((s.U,1)),1)[np.arange(s.U),t];return (c[:s.S].sum(),c[s.a].sum(),c[s.b].sum()) if parts else float(c.sum())
    def table(s,t):
        o={};g=lambda k:o.setdefault(int(s.n[k]),{})
        for i in np.nonzero(t[:s.S]<s.K)[0]: g(t[i]).setdefault('s',[[]])[0].append(int(s.x[i]))
        for i in range(64):
            a,b=t[s.S+i],t[s.S+64+i];e=lambda k,w:g(k).setdefault('l',[]).append(['KV'[i//32],i%32//4,i%4,w])
            if a<s.K and a!=b: e(a,3)
            if b<s.K: e(b,2)
        return [[n,o[n]] for n in sorted(o)]
def walk(T,p,end,w):
    """bytes at n = p + 1 .. end from the table alone (own count)"""
    q=np.full(64,4);st=[8]*768;by=lambda:96+sum(F.cost(int(v)) for v in st);E={n:e for n,e in T};o=[];sb=by();per=lambda:int(sum(17408 if v==4 else 13312 if v==3 else (9472,9216)[i//32] for i,v in enumerate(q)));pb=per()
    for n in range(p,end+1):
        e=E.pop(n,None)
        if e:
            for x in(x for g in e.get('s',[]) for x in g): assert st[x]==8 and w[x]<8;st[x]=int(w[x])
            for r,l,h,v in e.get('l',[]): i=32*(r=='V')+4*l+h;assert v<q[i];q[i]=v
            sb,pb=by(),per()
        o.append(sb+WIN+blk(n)*pb)
    assert not E;return np.array(o[1:]),q
# ---------------------------------------------------------------- program
def chunks(c,I,per):
    """units I (state) by width, sorted by price, joined"""
    o=[]
    for v in np.unique(c.w[I]) if len(I) else []: j=I[c.w[I]==v];j=j[np.argsort(c.C[j,0],kind='stable')];o+=np.array_split(j,max(1,round(len(j)/per)))
    return o
def dual(c,I,kv,need,per,tl=200,ub=None):
    """LP over chunks of state units I and (kv) the KV cuts -> multipliers"""
    G=chunks(c,I,per);C=[c.C[g].sum(0) for g in G];s=[c.sv[g].sum(0) for g in G]
    if kv: C+=list(c.C[c.S:]);s+=list(c.sv[c.S:])
    C,s=np.array(C),np.array(s);n,K=C.shape;d=(C-np.append(C[:,1:],np.zeros((n,1)),1)).ravel();id_=np.arange(n*K).reshape(n,K);R=[(id_[:,:-1].ravel(),1.),(id_[:,1:].ravel(),-1.)];r1=n*(K-1);rows=[np.arange(r1)]*2;cols=[x for x,_ in R];val=[np.full(r1,v) for _,v in R];r=r1
    if kv: a,b=id_[len(G):len(G)+64].ravel(),id_[len(G)+64:].ravel();j=np.arange(len(a))+r;rows+=[j,j];cols+=[b,a];val+=[np.ones(len(a)),-np.ones(len(a))];r+=len(a)
    k=np.nonzero(need>0)[0];u=1e5;j=np.repeat(np.arange(len(k))[None],n,0)+r;rows.append(j.ravel());cols.append(id_[:,k].ravel());val.append(-(s[:,k]/u).ravel());h=np.concatenate([np.zeros(r),-need[k]/u]);r+=len(k);z=max(abs(d).max(),1e-30)
    o=linprog(d/z,A_ub=coo_matrix((np.concatenate(val),(np.concatenate(rows),np.concatenate(cols))),(r,n*K)).tocsr(),b_ub=h,bounds=(0,1),method='highs',options=dict(time_limit=tl))
    if o.x is None: raise ValueError(f'LP: {o.message}')
    l=np.zeros(K);l[k]=np.maximum(-o.ineqlin.marginals[-len(k):],0)*z/u;return l
def lag(c,I,kv,need,lam):
    """bound, best times of the single units under lam, reduced cost table R [unit, t = 0 .. K]"""
    J=np.concatenate([I,np.arange(c.S,c.U)]) if kv else I;L=np.cumsum((lam*c.sv[J])[:,::-1],1)[:,::-1];R=np.append(c.C[J]-L,np.zeros((len(J),1)),1);t=np.full(c.U,c.K);n=len(I);v=float(lam@need)
    if n: t[I]=R[:n].argmin(1);v+=R[:n].min(1).sum()
    if kv:      # first cut at a <= second at b
        a,b=R[n:n+64],R[n+64:];m=np.minimum.accumulate(a,1);q=(m+b);tb=q.argmin(1);v+=q.min(1).sum();t[c.b]=tb;t[c.a]=[int(a[i,:x+1].argmin()) for i,x in enumerate(tb)]
    F_=np.full((c.U,c.K+1),np.inf);F_[J]=R;return v,t,F_
def repair(c,t,R,need,J):
    t=t.copy();K=c.K;isb=np.zeros(c.U,bool);isb[c.b]=1;sl=c.freed(t)-need
    for k in range(K):      # pull forward the unit whose reduced cost rises least a byte
        while sl[k]<-1e-6:
            q=J[t[J]>k];q=q[~(isb[q]&(t[q-64]>k))] if len(q) else q;assert len(q),'nothing left';g=np.minimum(c.sv[q,k],-sl[k]);r=(np.maximum(R[q,k]-R[q,t[q]],0)+1e-15)/np.maximum(g,1e-9);i=q[r.argmin()];assert c.sv[i,k]>0;sl[k:t[i]]+=c.sv[i,k:t[i]];t[i]=k
    return t
def later(c,t,need,J,rounds=4):
    """push single units back as far as the room goes: most nats a byte first"""
    t=t.copy();sl=c.freed(t)-need;C=np.append(c.C,np.zeros((c.U,1)),1);isa=np.zeros(c.U,bool);isa[c.a]=1
    for _ in range(rounds):
        ch=0;o=J[np.argsort(-(c.C[J,0]/np.maximum(c.sv[J,-1],1)))]
        for i in o:
            if t[i]>=c.K: continue
            bad=np.nonzero(sl[t[i]:]<c.sv[i,t[i]:]-1e-6)[0];e=t[i]+(bad[0] if len(bad) else c.K-t[i]);e=min(e,t[i+64]) if isa[i] else e
            if e>t[i] and C[i,e]<C[i,t[i]]: sl[t[i]:e]-=c.sv[i,t[i]:e];t[i]=e;ch+=1
        if not ch: break
    return t
def solve(c,I,kv,need,per=12,tl=200):
    J=np.concatenate([I,np.arange(c.S,c.U)]) if kv else I
    if need.max()<=0: return np.full(c.U,c.K),0.
    lam=dual(c,I,kv,need,per,tl);v,t,R=lag(c,I,kv,need,lam);return later(c,repair(c,t,R,need,J),need,J),v
def exact(c,per=12,tl=200):
    I=np.arange(c.S);t,b=solve(c,I,True,c.need,per,tl);g=greedy(c);g=later(c,g,c.need,np.arange(c.U));t=min((t,g),key=c.cost);v=c.cost(t);return t,dict(cost=v,bound=b,gap=v/b-1 if b>0 else 0.)
def last(c,per=12,tl=200):
    """state last"""
    al=c.sv[c.S:].sum(0);q=np.nonzero(c.need>al+1e-6)[0];e=q[0] if len(q) else c.K;n1=np.where(np.arange(c.K)<e,c.need,0.);t=np.full(c.U,c.K);b=0.
    if e<c.K:      # everything of the KV at the latest at e
        c2=Case.__new__(Case);c2.__dict__.update(c.__dict__);end=c.C[:,e].copy();c2.C=c.C-end[:,None];c2.C[:,e:]=0.;c2.C=np.maximum(c2.C,0);t1,b1=solve(c2,np.zeros(0,int),True,n1,per,tl);t[c.S:]=np.minimum(t1[c.S:],e);t[c.b]=np.maximum(t[c.a],t[c.b]);b=b1+end[c.S:].sum();t2,b2=solve(c,np.arange(c.S),False,np.where(np.arange(c.K)>=e,c.need-al,0.),per,tl);t[:c.S]=t2[:c.S];b+=b2
    else: t,b=solve(c,np.zeros(0,int),True,c.need,per,tl)
    v=c.cost(t);d=t[:c.S];assert not (d<c.K).any() or d.min()>=t[c.S:].max();return t,dict(cost=v,bound=b,gap=v/b-1 if b>0 else 0.)
def kvonly(c,per=12,tl=200):
    need=c.need-c.B.sum();al=c.sv[c.S:].sum(0)
    if (need>al+1e-6).any(): return None,dict(cost=np.nan,bound=np.nan,gap=np.nan)
    t,b=solve(c,np.zeros(0,int),True,need,per,tl);t[:c.S]=0;b+=c.C[:c.S,0].sum();v=c.cost(t);return t,dict(cost=v,bound=b,gap=v/b-1 if b>0 else 0.)
def greedy(c,rank=None):
    """online; rank = fixed numbers a unit"""
    t=np.full(c.U,c.K);fr=0.
    for k in range(c.K):
        fr=(c.sv[:,k]*(t<k)).sum()
        while fr<c.need[k]-1e-6:
            up=t==c.K;up[c.b]&=t[c.a]<c.K;q=np.nonzero(up&(c.sv[:,k]>0))[0];r=rank[q] if rank is not None else c.C[q,k]/c.sv[q,k];i=q[r.argmin()];t[i]=k;fr+=c.sv[i,k]
    return t
def stages(c,seq):
    """whole memories in turn, each as late as the cap allows"""
    t=np.full(c.U,c.K);g=np.zeros(c.K);D={'3':c.a,'2':c.b,'s':slice(0,c.S)}
    for q in seq:
        k=np.nonzero(c.need>g+1e-6)[0]
        if not len(k): break
        t[D[q]]=k[0];g=c.freed(t)
    return t
# ---------------------------------------------------------------- report
PL=('greedy','fixed','SL','JKu','VK','JL','JK','KVO')
def plans(c,tl):
    o,i={},{};o['exact'],i['exact']=exact(c,tl=tl);o['SL'],i['SL']=last(c,tl=tl);o['KVO'],i['KVO']=kvonly(c,tl=tl);o['greedy']=greedy(c);r=np.argmin(abs(c.n-4224));o['fixed']=greedy(c,c.C[:,r]/np.maximum(c.sv[:,r],1));rk=c.C[:,r]/np.maximum(c.sv[:,r],1);rk=rk/rk.max();st=lambda a,b,s:greedy(c,rk+np.r_[np.full(c.S,s),np.full(64,a),np.full(64,b)]);o['JKu']=st(0.,4.,2.);o['VK']=greedy(c,rk+np.r_[np.full(c.S,8.),np.tile(np.repeat([0.,2.],32),2)[[*range(32,64),*range(32),*range(96,128),*range(64,96)]]]);o['JK']=stages(c,'3s2');o['JL']=stages(c,'32s')
    if c.cost(o['SL'])<i['exact']['cost']: o['exact']=o['SL'];i['exact'].update(cost=c.cost(o['SL']),gap=c.cost(o['SL'])/i['exact']['bound']-1)
    return o,i
def one(a):
    f,k,p,s,kk,tl,timed=a;P=P4.load(f);w=P['width'];H=LIM[k];M=int(cap(p,H)*(1+s));t0=time.time();S=PR.surv(k,H)
    try: c=Case(P4.Price(P,p,S,timed,kk),p,H,M,w);assert c.need.max()>0,'nothing has to go down'
    except (ValueError,AssertionError) as e: return f' {k} {p} {s:.2f} | {e}',None
    o,i=plans(c,tl);e=o['exact'];v={q:c.cost(t) for q,t in o.items() if t is not None};T={q:c.table(t) for q,t in o.items() if t is not None};sl={}
    for q in v:
        b,_=walk(T[q],p,p+H,w);assert (b<=M).all(),q;j=c.n[o[q].min()];y=b[max(j-p-1,0):];sl[q]=float((M-y).mean()/1e6)
    fl=np.interp(np.log2(np.arange(1,H+1)),np.log2([(x*(y-1))**.5 for x,y in P4.WINS]),P['floor']);n0=c.n[e.min()];q=S[n0-p+1:];floor=float(q@fl[:len(q)]);qs=lambda t:'never' if not (t<c.K).any() else ' '.join(str(int(c.n[x])) if x<c.K else 'never' for x in np.sort(t)[[0,len(t)//4,len(t)//2,3*len(t)//4,-1]])
    e_=e.copy();V=e_[c.a],e_[c.b];wd=4-(V[0]<c.K).astype(int)-(V[1]<c.K);kvl=max(e[c.S:][e[c.S:]<c.K].max(initial=-1),-1);bs=c.B[e[:c.S]<kvl].sum()/c.B.sum()
    t=f" {k:3} {p:5} {s:.2f} k_KV x{kk:g} | exact {v['exact']:.4g} nats a text (gap {100*i['exact']['gap']:.1f} %; state {c.cost(e,True)[0]:.3g}, 4>3 {c.cost(e,True)[1]:.3g}, 3>2 {c.cost(e,True)[2]:.3g}; the floor of any change beside it {floor:.3g}) | over exact, %: "+' '.join(f"{q} {100*(v[q]/v['exact']-1):.1f}" if q in v else f'{q} does not fit' for q in PL)+f" | SL gap {100*i['SL']['gap']:.1f} %; exact below SL at least {100*max(1-v['exact']/i['SL']['bound'],0):.1f} % | room left, MB: "+' '.join(f'{q} {x:.2f}' for q,x in sl.items())
    t+=f"\n     tokens of the first, 25 %, median, 75 %, last: heads {qs(e[:c.S])} | K 4>3 {qs(V[0][:32])} | V 4>3 {qs(V[0][32:])} | K 3>2 {qs(V[1][:32])} | V 3>2 {qs(V[1][32:])}; {100*bs:.0f} % of the state's bytes go before the last KV cut; at the end units at 4 / 3 / 2 bit: K {[int((wd[:32]==x).sum()) for x in(4,3,2)]} V {[int((wd[32:]==x).sum()) for x in(4,3,2)]}, heads still at 8 bit {int((e[:c.S]==c.K).sum())}; {time.time()-t0:.0f} s"
    return t,dict(cls=k,prompt=p,slack=s,kk=kk,cap=M,limit=H,cost=v,info=i,room=sl,floor=floor,tab=T)
def report(f,names,kk,tl,jobs,out,timed):
    P=P4.load(f);C=[(f,k,p,s,x,tl,timed) for x in kk for k in names for p in(60,1024,4096) for s in(0.,.1,.2,.4) if x==1 or p==60];J=[];print('FORECAST from',f,'| price source',P['src'],'| KV constant',P['kv_from'],'| timed' if timed else '| a unit\'s price does not depend on the token',flush=True)
    with mp.get_context('fork').Pool(jobs) as q:
        for t,j in q.imap(one,C,1): print(t,flush=True);j and J.append(j)
    if out: json.dump(J,open(out+'.new','w'),default=float);os.replace(out+'.new',out)
# ---------------------------------------------------------------- tests
def small(r):
    """a Case with 1 to 3 heads, KV of 1 unit K0.0 alone allowed (the rest free of bytes)"""
    c=Case.__new__(Case);c.S=int(r.integers(1,4));c.U=c.S+128;c.K=int(r.integers(3,6));c.m=np.arange(1,c.K+1)+int(r.integers(0,2));c.w=np.full(c.S,4);c.x=np.arange(c.S);c.B=np.full(c.S,float(r.integers(3,30)*1000));G=np.sort(r.random(c.K))[::-1]+.05;c.C=r.exponential(1,(c.U,1))*G;c.a=slice(c.S,c.S+64);c.b=slice(c.S+64,c.U);c.sv=np.concatenate([np.repeat(c.B[:,None],c.K,1),4096.*c.m*np.ones((64,1)),3840.*c.m*np.ones((64,1))]);off=np.r_[np.arange(c.S+2,c.S+64),np.arange(c.S+66,c.U)];c.sv[off]=0;c.C[off]=0;c.need=np.maximum.accumulate(r.random(c.K))*r.uniform(.4,.99)*c.sv.sum(0).min()-r.uniform(0,5000);c.need=np.maximum(c.need,-1.);return c
def brute(c,sl):
    import itertools;V=[i for i in range(c.S)]+[c.S,c.S+1,c.S+64,c.S+65];best=np.inf
    for q in itertools.product(range(c.K+1),repeat=len(V)):
        a0,a1,b0,b1=q[-4:]
        if b0<a0 or b1<a1: continue
        if sl and min(q[:-4])<c.K and min(q[:-4])<max(q[-4:]): continue
        t=np.array(q)[:,None]<=np.arange(c.K)
        if ((c.sv[V]*t).sum(0)<c.need-1e-6).any(): continue
        best=min(best,np.append(c.C[V],np.zeros((len(V),1)),1)[np.arange(len(V)),list(q)].sum())
    return best
def test():
    r=np.random.default_rng(0);g=[];h=[]
    for n in range(60):
        c=small(r)
        if c.S>2: c.K=min(c.K,4);c.m=c.m[:c.K];c.C=c.C[:,:c.K];c.sv=c.sv[:,:c.K];c.need=c.need[:c.K]
        b=brute(c,False);t,i=exact(c,per=1);assert i['bound']<=b+1e-7 and i['cost']>=b-1e-7,(i,b);g.append(i['cost']/b-1 if b>1e-9 else 0);b=brute(c,True);t,i=last(c,per=1);assert i['bound']<=b+1e-7 and i['cost']>=b-1e-7,('SL',i,b);h.append(i['cost']/b-1 if b>1e-9 else 0)
    print('60 small cases: bound <= brute force <= schedule PASS, for the free program and for state last; schedule over the optimum, % median and largest',np.round([100*np.median(g),100*max(g)],1).tolist(),np.round([100*np.median(h),100*max(h)],1).tolist(),'(tiny cases with units as large as the need; the real gaps are printed case by case)')
    P=P4.load();A=P4.Price(P,60,PR.surv('N4',5120));c=Case(A,60,5120,cap(60,5120),P['width']);o,i=plans(c,60)
    for q,t in o.items():
        if t is None: continue
        T=c.table(t);b,_=walk(T,60,5180,P['width']);f=UB+WIN+c.m*B4-c.freed(t);assert (b<=c.M).all() and all(b[n-61]==f[k] for k,n in enumerate(c.n) if n>60),q
    print('N4: bytes at every token by the table alone = program, never over the cap, all plans PASS; gap',i['exact']['gap'],'SL',i['SL']['gap'])
    Z=dict(P,a_st=P['a_st']*1e-6);c=Case(P4.Price(Z,60,PR.surv('N4',5120)),60,5120,cap(60,5120),P['width']);t,_=exact(c);assert t[c.S:].min()>=np.nonzero(c.need>c.B.sum())[0][0]-1;Z=dict(P,a_kv=P['a_kv']*1e-6);c=Case(P4.Price(Z,60,PR.surv('N4',5120)),60,5120,cap(60,5120),P['width']);t,i=exact(c);s,j=last(c);assert j['cost']<=i['cost']*1.02;print('state free: it goes first; KV free: exact = state last PASS\nsolve164 TEST PASS')
if __name__=='__main__':
    v=sys.argv[1:];g=lambda k,d:v[v.index(k)+1] if k in v else d
    if v[0]=='test': test()
    else: report(g('--price',P4.OUT),g('--cases','N16,N8,N4').split(','),[float(x) for x in g('--kk','1,.5,2').split(',')],float(g('--tl',200)),int(g('--jobs',8)),g('--out',None),'--timed' in v)
