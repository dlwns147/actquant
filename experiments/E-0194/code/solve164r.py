"""solve164r.py (host or gs14): the program of solve164.py (single heads, single KV units, no middle widths) with the REFITTED price (refit164.py). State classes fast / middle / slow have their own delay profile, so the ranking inside the state changes with time: the general solver (bound by Lagrangian over single units) is used, not the two queues
PLANS  exact | greedy online | four = ONE fixed order: all KV to 3, cheap heads, all KV to 2, dear heads; unit by unit, inside a stage by price a byte at 4,224 tokens; a head is cheap if a byte of it costs less there than the average byte of the KV's 3 > 2 | SL state last | KVO state at A2 from the prompt's end | STAT everything at its last width from the prompt's end (at today's cap the only static plan that fits)
TURNS  pairs (head, KV cut) where the cheaper per freed byte is not the same one at all grid tokens between the exact plan's first and last event; share of pairs, heads and cuts with at least one turn, and the turns that exact really uses: pairs where the order of the two in the exact plan is not the order by price a byte at 4,224
  report [--cases ..] [--models mem,abc,one] [--p 60,1024] [--jobs N] [--out J] [--price F]   |  test"""
import os,sys,json,time
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,multiprocessing as mp
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import refit164 as RF,solve164 as S4
PR,cap,LIM=S4.PR,S4.cap,S4.LIM;PL=('exact','greedy','four','SL','KVO','STAT')
def case(P,k,p,model,K=None):
    H=LIM[k];w=P['width'].astype(int);M=int(cap(p,H));c=S4.Case(RF.Price(P,p,PR.surv(k,H),model,K),p,H,M,w);c.w=c.w+10*P['band'][c.x];return c,w,M,H      # chunks of the linear program: one width AND one memory class
def ratio(c,k): return c.C[:,k]/np.maximum(c.sv[:,k],1)
def split(c): r=int(np.argmin(abs(c.n-4224)));return ratio(c,r),ratio(c,r)[:c.S]<c.C[c.b,r].sum()/c.sv[c.b,r].sum()
def four(c): q,ch=split(c);q=q/q.max();return S4.greedy(c,q+np.r_[np.where(ch,2.,6.),np.zeros(64),np.full(64,4.)])
def plans(c,tl):
    o={};o['exact'],i=S4.exact(c,tl=tl);o['SL'],j=S4.last(c,tl=tl);o['KVO'],_=S4.kvonly(c,tl=tl);o['greedy']=S4.greedy(c);o['four']=four(c);o['STAT']=np.zeros(c.U,int)
    b=min(o,key=lambda q:c.cost(o[q]))
    if c.cost(o[b])<c.cost(o['exact']): o['exact']=o[b]
    return o,i['bound'],j
def turns(c,t):
    e=t[t<c.K];ks=np.arange(e.min(),e.max()+1);R=np.stack([ratio(c,k) for k in ks]);h,v=R[:,:c.S],R[:,c.S:];s=h[:,:,None]<v[:,None];f=(s!=s[:1]).any(0);r=int(np.argmin(abs(c.n-4224)));a,b=ratio(c,r)[:c.S],ratio(c,r)[c.S:];u=((a[:,None]<b[None])!=(t[:c.S,None]<=t[None,c.S:]))&(t[:c.S,None]!=t[None,c.S:]);return dict(pairs=float(f.mean()),heads=float((f.any(1)).mean()),cuts43=int(f[:,:64].any(0).sum()),cuts32=int(f[:,64:].any(0).sum()),bytes=float(c.B[f.mean(1)>.1].sum()/c.B.sum()),used=float(u.mean()))
def one(a):
    f,k,p,m,tl=a;P=RF.load(f);t0=time.time();c,w,M,H=case(P,k,p,m);o,b,_=plans(c,tl);v={q:c.cost(o[q]) for q in PL};e=o['exact'];T=turns(c,e);_,ch=split(c)
    for q in PL: y,_=S4.walk(c.table(o[q]),p,p+H,w);assert (y<=M).all(),q
    x=c.cost(e,True);md=lambda i:int(c.n[min(int(np.median(e[i])),c.K-1)]);hd=np.arange(c.S);t=f" {k} prompt {p} model {m}: "+' '.join(f'{q} {v[q]:.2f}' for q in PL)+f" | bound {b:.2f}, gap {100*(v['exact']/b-1):.1f} % | parts of exact: state {x[0]:.2f}, 4>3 {x[1]:.2f}, 3>2 {x[2]:.2f} | median token of exact: K 4>3 {md(np.arange(c.S,c.S+32))}, V 4>3 {md(np.arange(c.S+32,c.S+64))}, cheap heads ({int(ch.sum())}, {100*c.B[ch].sum()/c.B.sum():.0f} % of the state's bytes) {md(hd[ch])}, K 3>2 {md(np.arange(c.S+64,c.S+96))}, V 3>2 {md(np.arange(c.S+96,c.U))}, dear heads {md(hd[~ch])}\n     winner (head or KV cut) turns with the token count: {100*T['pairs']:.0f} % of the {c.S*128:,} pairs; {100*T['heads']:.0f} % of heads, {T['cuts43']} of 64 cuts 4>3, {T['cuts32']} of 64 cuts 3>2 in at least one; pairs taken by exact against the fixed price order {100*T['used']:.0f} %; {time.time()-t0:.0f} s"
    return t,dict(cls=k,prompt=p,model=m,cost=v,bound=b,turns=T,cheap=c.x[ch].tolist(),tab={q:c.table(o[q]) for q in PL})
def report(f,cs,ms,ps,jobs,out,tl):
    print(f'FORECAST, nats a text, floor apart; prices {RF.load(f)["src"]}, constants refit164 (post hoc, fit texts), today\'s caps',flush=True);J=[]
    with mp.get_context('fork').Pool(jobs) as q:
        for t,j in q.imap(one,[(f,k,p,m,tl) for m in ms for k in cs for p in ps],1): print(t,flush=True);J.append(j)
    if out: json.dump(J,open(out+'.new','w'),default=float);os.replace(out+'.new',out)
def test(f):
    P=RF.load(f);K=np.repeat(P['K_abc'][2:3],5,0);c,w,M,H=case(P,'N4',60,'abc',K);import price164 as P4,solve164m as Sm;A=RF.Price(P,60,PR.surv('N4',H),'abc',K);o,b,_=plans(c,60);v={q:c.cost(t) for q,t in o.items()}
    class B:      # one profile for all: solve164m's dynamic program has to agree
        def G(s,n): g=A.G(n)[0];return [g,g]
    D=np.zeros((768,5));D[np.arange(768),[Sm.IX[int(x)] for x in w]]=P['a_st'];D=np.maximum.accumulate(D[:,::-1],1)[:,::-1];d=Sm.Case(B(),60,H,M,Sm.squeue(D,w,{6:[0]*768,4:[0]*768},0),P['a_kv']);R=Sm.plans(d);x={q:sum(d.cost(z)) for q,z in R.items()};print('N4, one profile: exact',round(v['exact'],4),'against the dynamic program',round(x['exact'],4),'; state last',round(v['SL'],4),round(x['SL'],4));assert abs(v['exact']/x['exact']-1)<.02 and abs(v['SL']/x['SL']-1)<.02
    t=turns(c,o['exact']);assert abs(b/v['exact']-1)<.03 and all(v['exact']<=y+1e-9 for y in v.values());ch=split(c)[1];q=o['four'];S_=c.S;n=lambda i:q[i][q[i]<c.K];assert n(np.arange(S_,S_+64)).max()<=n(np.arange(S_)[ch]).min() and n(np.arange(S_)[ch]).max()<=n(np.arange(S_+64,c.U)).min() and n(np.arange(S_+64,c.U)).max()<=n(np.arange(S_)[~ch]).min();print('four stages in their order, all plans under the cap, turns',t,'\nsolve164r TEST PASS')
if __name__=='__main__':
    v=sys.argv[1:];g=lambda k,d:v[v.index(k)+1] if k in v else d;f=g('--price',RF.OUT)
    test(f) if v[0]=='test' else report(f,g('--cases','N16,N8,N4').split(','),g('--models','mem,abc,one').split(','),[int(x) for x in g('--p','60').split(',')],int(g('--jobs',6)),g('--out',None),float(g('--tl',200)))
