"""gpu183.py [cpu] (step 183): unit test of kern183.py / state183.py, no model -> last line 'gpu183 PASS' / 'FAIL'. cpu = kernel sources by trishim190.py (algebra; the order of sums: laycmp183.py)
 path      the real step of joint179w (state179.step159 on the kernels of kern158.py, with the drivers' xl_layer) against state183's: stores 8 bit, A2-like mixed, 6, 4, 3, 2 bit; heads change store as the run goes (queue copied as convert does); rows: all heads at 8 bit, mixed, mode 1, 0 (fp32 phase), 3, idle; the loss on in half the rows
           after every write: outputs, codes, scales and queue of every head IN ITS STORE, codes and scales of every store whole, counters, loss counts, fp32 slab, M0 of the last layer
 row       a gate a row (joint179p: cmp191.step_cmp on the kernels as they are without kern158) against state183's
 speed     24 layers in a CUDA graph, ms a step: kernels before step 180 | kern180 | kern183; path case at 50 and 100 rows, row-gate case at 100"""
import os,sys,time,json,types
CPU='cpu' in sys.argv[1:];sys.argv=sys.argv[:1];import torch,numpy as np,test190s1 as TS,sw194 as SW,kern158 as K8;from sw194 import C,BN,G,K,V,d170,W,ls126
import gdn126s as GS,cmp191k as K9,gdn190r as G9,state179 as S158,two139u as V2
torch.set_grad_enabled(False);dev=torch.device('cpu' if CPU else 'cuda');QN=('codes','aux','qp','qps','qv','qvs');M=8;H,Hk=32,16;raw=lambda t:t.contiguous().reshape(-1).view(torch.uint8);PER=GS.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':',1)[0]))['auto_max'])
if CPU:
    import trishim190 as TR;f0=TR.fake
    def fake():
        m=f0();tl=m['triton.language'];tl.exp2=TR.f1(torch.exp2);tl.sqrt_rn=TR.f1(torch.sqrt);tl.extra.cuda=types.SimpleNamespace(libdevice=tl.extra.libdevice);m['triton'].next_power_of_2=lambda n:1<<(n-1).bit_length();return m
    TR.fake=fake;TR.NM[torch.int8]='int8';TR.DT['int8']=torch.int8;TR.T.__or__=lambda s,o:s._bin(o,lambda a,b:a|b);TR.T.__ne__=lambda s,o:s._bin(o,lambda a,b:a!=b,cmp=True);N=TR.load_mods(('gdn98k','gdn98x','gdn126s','gdn190r','cmp191k','kern158','kern180','kern183'))
    for n in('gdn126s','cmp191k','gdn190r','kern158','kern180','kern183'): sys.modules[n]=getattr(N,n)
    GS,K9,G9,K8=N.gdn126s,N.cmp191k,N.gdn190r,N.kern158;SW.K9=C.K9=K9;SW.G9=BN.G9=G9;S158.K=S158.S8.K=K8
ROWK={(m,n):getattr(m,n) for m,n in((GS,'_sts'),(K9,'_m0'),(K9,'_comp'),(G9,'_rsr'))}      # the kernels with a gate a row
def gate(row):
    if row: [setattr(m,n,f) for (m,n),f in ROWK.items()]
    else: K8.install()
import state180 as Z0,state183 as Z
BN.LAM=32.
class XL: F={};ix={};X=None;m=None;acc=None
def xl_f(k,j,L,x):
    f=torch.zeros(x.shape,device=x.device);ix=np.zeros(x.shape[1],int)
    for h,(b,co,ao,nb,na) in enumerate(L.heads): nr=128*128//32 if b==2 else 128;ix[ao:ao+na]=h;f[:,ao+nr:ao+na]=(torch.tensor(XL.X[:,j,h],device=x.device)[:,None] if k<2 else float(S158.X.xl[k-2][j,h]))
    XL.F[k,j]=f;XL.ix[k,j]=torch.tensor(ix,device=x.device)
exec(Z.XT[1],globals());XLOLD=xl_layer;OLD=S158.step159
z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t,device=dev);cpu=torch.device('cpu')
WIDE=[8,None,6,4,3,2];MIX=[2,3,4,6,8,2,3,4]*4
class Side:
    """one copy of all stores of nl layers"""
    def __init__(s,m,nl,seed,f32=None):
        g=torch.Generator().manual_seed(seed);s.lay=[[G.Lay(torch.tensor(MIX if w is None else [w]*H),torch.rand(H,K,generator=g)+.5,dev) for w in WIDE] for _ in range(nl)];s.d=[];s.cs=[];s.st=[];co=lambda w:((torch.rand(H,3,generator=g)-.5)*torch.tensor([.06,.8,.8])*(1+3*(torch.arange(H)%5==0))[:,None]).contiguous();s.co=[[co(w) for w in WIDE] for _ in range(nl)]
        for j in range(nl):
            s.d.append([{q:t.clone() for q,t in x.items() if q!='mode' and q!='f32'} for x in s.d[0]] if j else [{q:t.to(dev) for q,t in TS.make_layer(L.bits,m,cpu,seed*100+k)[1].items()} for k,L in enumerate(s.lay[0])]);s.cs.append([z(m,H,5) for _ in WIDE]);s.st.append([z(m,H,3) for _ in WIDE])
            for k in range(6): s.d[j][k]['mode']=torch.full((m,),-1,dtype=torch.int32,device=dev)
            s.d[j][0]['f32']=(torch.randn(m,H,K,V,generator=g)*.3).to(dev) if f32 is None else f32
        s.nl=nl;s.dA={};s.acc=torch.zeros(6,24,m,H,device=dev);s.cnt=z(m,t=torch.int32);s.Y=None;s.SS=z(m,H,K,V)
        s.M=[types.SimpleNamespace(L={j:s.lay[j][k] for j in range(nl)},d={j:s.d[j][k] for j in range(nl)},co={j:s.co[j][k].to(dev) for j in range(nl)},cs={j:s.cs[j][k] for j in range(nl)},st=[s.st[j][k] for j in range(nl)],kap=127. if WIDE[k]>4 else .5,tau=.02,wid=WIDE[k]) for k in range(2,6)]
    def use(s):
        n=range(s.nl);W.L,W.d,W.co,W.cs=({j:x for j,x in zip(n,q)} for q in([a[1] for a in s.lay],[a[1] for a in s.d],[a[1].to(dev) for a in s.co],[a[1] for a in s.cs]));W.st=[a[1] for a in s.st];W.cnt=s.cnt;W.kap,W.tau=.5,.01
        C.CO=np.stack([a[0].numpy() for a in s.co]);C.CS.clear();C.CS.update({j:(s.co0[j],s.cs[j][0]) for j in n});C.KAP,C.TAU=127.,.01;C.BUF.clear();BN.S.st=[a[0] for a in s.st];S158.X.M=s.M;S158.X.dA=s.dA;XL.acc=s.acc
        if s.Y is not None: C.BUF['Y']=s.Y
    @property
    def co0(s):
        if not hasattr(s,'_c'): s._c=[a[0].to(dev) for a in s.co]
        return s._c
def setup(m,nl,f32=None):
    A,B=Side(m,nl,3,f32),Side(m,nl,3,f32);r=np.random.RandomState(5);X=S158.X;X.use=[r.rand(24,H)<.8 for _ in range(4)];X.use[0][:,3]=False;X.xl=[-r.rand(24,H).astype(np.float32)*.05 for _ in range(4)];X.at=[torch.zeros(m,H,dtype=torch.int8,device=dev) for _ in range(nl)];X.g={(k,q):torch.full((m,H),-1,dtype=torch.int32,device=dev) for k in range(6) for q in range(nl)}
    XL.X=np.repeat(-r.rand(1,24,H).astype(np.float32)*.05,m,0);XL.F.clear();XL.ix.clear();XL.m=torch.ones(m,device=dev);XL.m[::2]=0;Z.FX.clear();BN.S.ut=[TS.tables(None,1,H)[:,0].contiguous().to(dev)]*nl;d170.NLAY[0]=nl;d170.TT=d170.SB=(torch.arange(m,dtype=torch.int32)*7+37).to(dev);ls126._C.clear();return A,B
def modes(S,kind):
    for j in range(S.nl):
        for k in range(6): a=(S158.X.at[j]==k).any(1);S.d[j][k]['mode'].copy_(torch.where(a,torch.where(kind==2,2,kind),-1).int())
def inputs(m,s): return tuple(t.to(dev) for t in TS.inputs(m,H,Hk,cpu,s))
def one(S,fn,inp,new,j,PERX=PER):
    m=S.SS.shape[0];o=z(m*H,V,t=torch.bfloat16);L,d=S.lay[j][0],S.d[j][0]
    if new!=1: XLOLD(j,L,d)
    fn(GS,None,j,*inp,o,L,d,S.SS,True,m,H,Hk,K,V,M,4,{},PERX);S.Y=C.BUF['Y'];return o
def head(d,L,rh):
    """bytes of the heads rh = bool [rows, H] of one store"""
    out=[];m=rh.shape[0]
    for q in('qp','qps','qv','qvs'): x=d[q].view(m,M,H,-1).transpose(1,2);out.append(raw(x[rh]))
    return out
def path(m,n):
    t0=time.time();gate(False);A,B=setup(m,1);X=S158.X;at=X.at[0];r=np.random.RandomState(8);kind=torch.full((m,),2,device=dev);bad=tot=0;E={}
    kind[2]=1;kind[3]=0;kind[4 if m>5 else 1]=3;moved=0
    def cmp(q,a,b,s):
        nonlocal bad,tot
        x=int((raw(a)!=raw(b)).sum());tot+=raw(a).numel();bad+=x
        if x and q not in E: E[q]=(s,x)
    for s in range(n):
        for i in range(0 if s==0 else 1,m) if s%(1 if CPU else 5)==0 else ():      # some heads move: 8 bit -> any store its menu allows, or on to a lower one / A2
            if i==3: continue
            for h in range(H):
                f=int(at[i,h])
                if f==1 or r.rand()>(.45 if s==0 else .1): continue
                c=[k for k in range(2,6) if k>f and X.use[k-2][0,h]]+[1];t=int(c[r.randint(len(c))]);at[i,h]=t;moved+=1
                for S in(A,B):
                    for q in('qp','qps','qv','qvs'): S.d[0][t][q][i][:,h]=S.d[0][f][q][i][:,h]
        if s==0 and m>5: at[5]=5;at[5][~torch.tensor(X.use[3][0])]=1
        for S in(A,B): modes(S,kind)
        for S in(A,B):
            if m>6: [S.d[0][k]['mode'].__setitem__(6,-1) for k in range(6)]      # an idle row
        inp=inputs(m,100+s);Z.off();A.use();oa=one(A,OLD,inp,0,0);d170.TT.sub_(1);Z.on();B.use();ob=one(B,S158.step183,inp,1,0)
        live=torch.ones(m,H,dtype=torch.bool,device=dev)
        if m>6: live[6]=False
        cmp('o',oa.view(m,H,V)[live],ob.view(m,H,V)[live],s);act=live&(kind>=2)[:,None];cmp('Y',A.Y[act],B.Y[act],s);cmp('f32',A.d[0][0]['f32'],B.d[0][0]['f32'],s);cmp('acc',A.acc,B.acc,s);cmp('cnt',A.cnt,B.cnt,s)
        for k in range(6):
            for q in('codes','aux'): cmp(f'{k}.{q}',A.d[0][k][q],B.d[0][k][q],s)
            for q,a,b in zip(('qp','qps','qv','qvs'),head(A.d[0][k],None,(at==k)&live),head(B.d[0][k],None,(at==k)&live)): cmp(f'{k}.{q}',a,b,s)
            cmp(f'{k}.CS',A.cs[0][k],B.cs[0][k],s);cmp(f'{k}.ST',A.st[0][k],B.st[0][k],s)
    Z.off();c=[A.cs[0][k][...,:2].double().sum((0,1)).tolist() for k in range(6)];print(f'[path] {m} rows, {n} writes, {moved} moves; heads by store at the end {[int((at==k).sum()) for k in range(6)]}; writes and guard hits a store {[(int(a),int(b)) for a,b in c]}; writes under the loss {int(A.acc.sum())}: {bad} of {tot} bytes differ {E} ({time.time()-t0:.0f} s)',flush=True);return bad==0 and all(a>0 for a,_ in c) and float(A.acc.sum())>0
def row(m,n,w):
    t0=time.time();gate(True);A,B=setup(m,1);bad=tot=0;E={};A.d[0][0]['mode'][:]=2;A.d[0][0]['mode'][1]=1;A.d[0][0]['mode'][2]=0;A.d[0][0]['mode'][3]=-1;B.d[0][0]['mode'].copy_(A.d[0][0]['mode']);k=WIDE.index(w)
    for S in(A,B):
        if k: S.d[0][k].update(f32=S.d[0][0]['f32'],mode=S.d[0][0]['mode']);S.lay[0][0]=S.lay[0][k];S.d[0][0]=S.d[0][k]
    for s in range(n):
        inp=inputs(m,300+s);R=[]
        for S,f in((A,Z.off),(B,Z.on)):
            f();S.use();o=z(m*H,V,t=torch.bfloat16);C.step_cmp(GS,None,0,*inp,o,S.lay[0][0],S.d[0][0],S.SS,True,m,H,Hk,K,V,M,4,{},PER);S.Y=C.BUF['Y'];R.append(o.view(m,H,V))
            if S is A: d170.TT.sub_(1)
        lv=torch.arange(m,device=dev)!=3;act=A.d[0][0]['mode']>=2
        for q,a,b in(('o',R[0][lv],R[1][lv]),('Y',A.Y[act],B.Y[act]),*((q,A.d[0][0][q],B.d[0][0][q]) for q in('codes','aux','f32')),*((q,A.d[0][0][q][lv],B.d[0][0][q][lv]) for q in('qp','qps','qv','qvs')),('CS',A.cs[0][0],B.cs[0][0]),('ST',A.st[0][0],B.st[0][0])):
            x=int((raw(a)!=raw(b)).sum());tot+=raw(a).numel();bad+=x
            if x and q not in E: E[q]=(s,x)
    Z.off();c=A.cs[0][0][...,:2].double().sum((0,1)).tolist();print(f'[row] {m} rows, {n} writes, {w} bit: {bad} of {tot} bytes differ {E}; writes, guard hits {c} ({time.time()-t0:.0f} s)',flush=True);return bad==0 and c[0]>0
def speed(m,row_):
    gate(row_);nl=24;f32=z(m,H,K,V);A,_=setup_one(m,nl,f32);r=np.random.RandomState(2);X=S158.X;kind=torch.full((m,),2,device=dev);XL.m[:]=1
    for j in range(nl):
        if not row_: u=np.stack([np.ones(H,bool),np.zeros(H,bool),*(X.use[k][j] for k in range(4))]);p=np.array([.3,0,.15,.2,.2,.15])[:,None]*u;p/=p.sum(0);X.at[j].copy_(torch.tensor(np.stack([[r.choice(6,p=p[:,h]) for h in range(H)] for _ in range(m)]).astype(np.int8)))
    modes(A,kind);inp=inputs(m,1);R=[];from_=torch.profiler
    for nm in('before 180','180','183'):
        Z.off();Z0.off()
        if row_ and nm=='180': continue
        (Z0.on if nm=='180' else Z.on if nm=='183' else (lambda:None))();A.use();o=z(m*H,V,t=torch.bfloat16)
        def step():
            for j in range(nl):
                L,d=A.lay[j][0],A.d[j][0];a=(GS,None,j,*inp,o,L,d,A.SS,True,m,H,Hk,K,V,M,4,{},PER)
                if row_: C.step_cmp(*a)
                else:
                    if nm!='183': XLOLD(j,L,d)
                    (S158.step183 if nm=='183' else OLD)(*a)
            A.Y=C.BUF['Y']
        step();step();torch.cuda.synchronize();gr=torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr): step()
        gr.replay();torch.cuda.synchronize();t=time.time()
        for _ in range(20): gr.replay()
        torch.cuda.synchronize();ms=(time.time()-t)*50;R.append((nm,ms))
        with from_.profile(activities=[from_.ProfilerActivity.CUDA]) as pr:
            for _ in range(3): gr.replay()
            torch.cuda.synchronize()
        ks=sorted(((e.key[:28],round(e.self_device_time_total/3000,2),e.count//3) for e in pr.key_averages() if e.self_device_time_total),key=lambda x:-x[1]);print(f'[speed] {"row gate" if row_ else "path"}, {m} rows, {nm}: {ms:.1f} ms a step; launches {sum(x[2] for x in ks)}; {ks[:7]}',flush=True);del gr
    Z.off();Z0.off();print(f'[speed] {"row gate (all 8 bit)" if row_ else "path (30 % at 8 bit, the rest over 6 4 3 2, A2 empty)"}, {m} rows, ms a step of 24 layers with the loss: '+', '.join(f'{a} {b:.1f}' for a,b in R),flush=True)
def setup_one(m,nl,f32):
    """setup() with one full copy of the stores (24 layers)"""
    global Side
    K_=Side;n=[0]
    class One(K_):
        def __init__(s,*a):
            n[0]+=1
            if n[0]==1: K_.__init__(s,*a)
    Side=One
    try: return setup(m,nl,f32)
    finally: Side=K_
if __name__=='__main__':
    if not CPU: print(torch.cuda.get_device_name(),flush=True)
    gate(False);Z.on();assert Z.N.get('loss_in_kernel')==1 and hasattr(S158,'step183'),'the loss was not taken';Z.off();ok=path(*((5,3) if CPU else (60,50)))
    for w in((8,2) if CPU else (8,6,4,3,2)): ok&=row(*((4,2) if CPU else (60,30)),w)
    if not CPU: speed(50,False);torch.cuda.empty_cache();speed(100,False);torch.cuda.empty_cache();speed(100,True)
    print('[k183]',Z.N);print('gpu183','PASS' if ok else 'FAIL');sys.exit(not ok)
