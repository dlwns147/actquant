"""test179k.py (step 179, container, CPU): tests of pkv179k.py / attn179k.py. gpu179k.py runs codec and values on a card with the same functions
  codec    token by token, win179's own functions on its BF16 arena against this store: joins, V tokens leaving, new blocks, lowerings (also with V's block half coded, also two widths in one token), tables, PM-KVQ (exact first token), static 4 / 3 / 2 bit, slots used again: what a reader sees after every token, bit for bit; pages whole; bytes = the ledger's formula; checks inside
  kernel   the CUDA source built with g++, twins of ring (fp32) and merge: against a dense softmax in fp64 on the stored values, and against the BF16 path
  build    the CUDA build, registers
  run [j p ..]   test179.py's runs (real drivers, refill, ledgers, ref179 at every looked token) on this store, against the same runs on the BF16 arena: tokens, records, bytes, crc of all values"""
import os,sys,json,types,ctypes,subprocess,hashlib,time,glob,numpy as np,torch
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);torch.set_grad_enabled(False)
if not (len(sys.argv)>1 and sys.argv[1] in('one','run','given')): _a='/SSD/actquant_rloop/E-0194/';os.environ.update(E170_DM='1',E190_LAM='32',E190_EPS='0.2',E168_PLAN=_a+'U8.pt',E191_CMP='U8a',E194_PLANB=_a+'A2.pt',E194_CMPB='A2',E93_MF='8',E194_COPY='0')      # the engine's modules read them when they load
import cpu163 as T,win179 as W9,pkv179k as K
ATT,BF,SD=T.ATT,T.BF,T.SD
def ns(packed):
    import joint179;a=sys.argv;sys.argv=['joint179.py','--spec',SD+'s179j.json','--out','/tmp/x179'];t,F=joint179.text();g=dict(__name__='drv179',__file__=F)
    try: exec(compile(K.adapt(t) if packed else t,'drv179','exec'),g)
    finally: sys.argv=a
    g['CHK']=False;return g
class L0:
    """what the functions read of a ledger row. u: 64 widths (Tab), w: 8 (PMK), kvw (SPs)"""
    def __init__(s,j,p,kvw=2): s.j,s.kvw,s.nc=j,kvw,p;s.b=[0]*(p//128);s.u=[4]*64;s.wu=list(s.u);s.w=[4]*8;s.w0=list(s.w);s.ev=[];s.tab={};s.x=0
    def go(s,U):
        """units (Tab) or layers (PMK) to a width -> events, as Unit.act / ref172"""
        if s.j=='PMK': s.ev=[(z,w) for w in(3,2) for z,v in U if s.w[z]>w>=v];[s.w.__setitem__(z,min(v,s.w[z])) for z,v in U];return
        q={}
        for i,w in U:
            while s.u[i]>w: s.u[i]-=1;q.setdefault((s.u[i],'KV'[i//32],i%32//4),[]).append(i%4)
        s.ev=[(ro,l,sorted(h),w) for (w,ro,l),h in sorted(q.items(),key=lambda v:(-v[0][0],v[0][1],v[0][2]))]
class Pair:
    """N slots over both stores"""
    def __init__(s,N,NB,dev,cap=None,first=True,ref=True):
        s.g0,s.g1=ns(False),ns(True);s.N,s.NB,s.dev=N,NB,dev;s.gn=torch.Generator(device=dev).manual_seed(1);s.G=[s.g0,s.g1] if ref else [s.g1];s.E=[];z=lambda:torch.zeros(N,4,256,256,dtype=BF,device=dev)
        for g in s.G: T.setup(g,N,NB,dev);J=g['J'];J.T2=NB*128;J.rows=[None]*N;J.arg={};s.E.append(types.SimpleNamespace(att=ATT,dev=dev,items=[None]*N,lens=torch.zeros(N,dtype=torch.long,device=dev),cache=types.SimpleNamespace(layers={i:types.SimpleNamespace(li=i,nkv=4,D=256,Tcap=1024,wk=z(),wv=z(),ak=torch.zeros(N,4*256*1024*3//8+4*256*8*4,dtype=torch.uint8,device=dev),av=torch.zeros(N,4*256*1024*3//8+4*256*8*4,dtype=torch.uint8,device=dev)) for i in ATT})))
        ref and W9.bind(s.g0);K.names(s.g1);s.g1['J'].ov=s.st=K.Store(ATT,N,NB,cap or (N*NB*256,N*NB*64),dev,first);K.bind(s.g1);W9.S.eng=s.E[0]
    def new(s,r,j,p,U=(),kvw=2,chk=True):
        """slot r gets a prompt of p tokens and events U at its end"""
        s.st.reset(r);X={(i,o):T.data(s.gn,max(p,1),s.dev)[:,:p] for i in ATT for o in 'KV'};q=128*(p//128)
        for g,e in zip(s.G,s.E):
            J=g['J'];J.rows[r]=dict(rid=f'r{r}',group=f'g{r}',meta=dict(j=j,kvw=kvw));J.led[r]=L=L0(j,p,kvw);e.items[r]=1;e.lens[r]=p
            if g is s.g0: [a[r].zero_() for t in J.ov.values() for a in t]
            for i in ATT:
                y=e.cache.layers[i];y.wk[r]=0;y.wv[r]=0
                for o,w in(('K',y.wk),('V',y.wv)):
                    x=X[i,o]
                    if q: W9.join(i,r,o,x[:,:q],p,j,chk) if g is s.g0 else K.join(y,i,r,o,x[:,:q],p,j,chk)
                    w[r][:,torch.arange(q,p,device=s.dev)%256]=x[:,q:]
            J.a2[r]=q;L.go(U);s.down(g,e,r,L,chk)
    def down(s,g,e,r,L,chk):
        if L.j=='Tab': g['down'](e,r,L,chk)
        elif g is s.g0: [W9.halve(e,r,z,w,len(L.b),chk) for z,w in L.ev]
        else: K.lowers(e,r,L,[(ro,z,h,w) for z,w in L.ev for ro in 'KV' for h in range(4)],chk)
    def step(s,R,U={},chk=True):
        """one token in the slots R; U[r]: events when its block ends"""
        X={(i,o):T.data(s.gn,s.N,s.dev).transpose(0,1) for i in ATT for o in 'KV'}
        for g,e in zip(s.G,s.E):
            J=g['J'];n={}
            for r in R: n[r]=int(e.lens[r])
            for r in range(s.N): e.items[r]=1 if r in R else None
            for i in ATT:
                y=e.cache.layers[i]
                for r in R: y.wk[r][:,n[r]%256]=X[i,'K'][r];y.wv[r][:,n[r]%256]=X[i,'V'][r]
            for r in R: e.lens[r]=n[r]+1
            (W9 if g is s.g0 else K).leave(e,e)
            for r in R:
                m=n[r]+1;L=J.led[r]
                if m%128: continue
                k=len(L.b);L.wu,L.w0=list(L.u),list(L.w);L.b.append(0);L.go(U.get(r,()));p=torch.arange(k*128,m,device=s.dev)%256;(W9 if g is s.g0 else K).new(e,e,r,k,k+1,p,L,chk);s.down(g,e,r,L,chk) if g is s.g0 else None;J.a2[r]=m
    def cmp(s,r):
        """what a reader sees, all layers and heads"""
        n=len(s.g0['J'].led[r].b);bad=0
        for i in ATT:
            for o in 'KV': bad+=not torch.equal(s.g0['oget'](i,r,o,0,n),s.g1['oget'](i,r,o,0,n))
        return bad
def codec(dev='cpu',steps=900,N=4):
    P=Pair(N,8,dev);rs=np.random.RandomState(0);n=dict(tokens=0,looks=0,lowered=0,rows=0,half=0,bad=0);end=[0]*N;wd={};st=P.st;kinds=['Tab','PMK','SPs4','Tab','SPs3','Tab','PMK','SPs2'];PR=[300,129,1,640,257,127,255,128,130,512];c=0
    def ev(L):
        if L.j=='SPs': return []
        U=[i for i in range(64 if L.j=='Tab' else 8) if (L.u if L.j=='Tab' else L.w)[i]>2];m=int(rs.choice([0,2,9,len(U)],p=[.2,.3,.35,.15]));o=[(int(i),int(rs.randint(2,(L.u if L.j=='Tab' else L.w)[i]))) for i in rs.permutation(U)[:m]];n['lowered']+=len(o);return o
    def fill(r):      # PM-KVQ lowered after a prompt of 129 tokens: win179.lowered itself fails there (one V token, the exact one); no real cap asks for it
        nonlocal c
        k=kinds[c%8];p=PR[c%10];c+=1;L=L0(k[:3],p);U=ev(L) if p>=128 and (k,p)!=('PMK',129) else [];n['half']+=bool(U and p%128 and p>128);P.new(r,k[:3],p,U,int(k[3:] or 2));end[r]=min(p+int(rs.randint(100,400)),1023);n['rows']+=1;look(r)
    def look(r):
        L=P.g1['J'].led[r];n['looks']+=1;n['bad']+=P.cmp(r);W=K.widths(L);q=len(L.b);assert int(st.by[r])==W9.held(q,W.tolist()),('bytes',r);[wd.__setitem__(int(w),wd.get(int(w),0)+1) for w in (W if q else ())]
    [fill(r) for r in range(N)]
    for t in range(steps):
        R=[r for r in range(N) if int(P.E[1].lens[r])<end[r]];U={r:ev(P.g1['J'].led[r]) for r in R if (int(P.E[1].lens[r])+1)%128==0};P.step(R,U);n['tokens']+=len(R);[look(r) for r in R if r in U or t%7==0 or int(P.E[1].lens[r])%128<3]
        if t%40==0 or U: st.audit()
        [fill(r) for r in range(N) if int(P.E[1].lens[r])>=end[r]]
    J0,J1=P.g0['J'],P.g1['J'];pq=max(float(((J0.pq[k]-J1.pq[k]).abs()/J0.pq[k].abs().clamp_min(1e-30)).max()) for k in J0.pq);st.audit();[st.reset(r) for r in range(N)];st.audit();free=st.nf==list(st.cap)
    # a pool that is full raises and changes nothing
    z=K.Store(ATT,1,8,(300,70),dev);a,h=np.divmod(np.arange(32),4);z.ensure(0,'K',a,h,0,2,4);z._sync(0,0,2);b=(z.h.copy(),list(z.nf))
    try: z.ensure(0,'V',a,h,0,2,4);full=False
    except K.Full: full=bool((z.h==b[0]).all() and z.nf==b[1])
    ok=not n['bad'] and not J0.bad and not J1.bad and free and full and len(wd)==3 and n['half']>0 and pq<1e-3
    print(f"[codec {dev}] {n['rows']} rows (table, PM-KVQ, static 4 3 2 bit) through {N} slots, {n['tokens']} tokens, {n['lowered']} units or layers sent down ({n['half']} prompts with V's block half coded); {n['looks']} looks at a whole row, all 8 layers: {n['bad']} differ from win179's BF16 arena (unit looks by width {dict(sorted(wd.items()))}); sums of the lowerings {pq:.0e} apart; full pool raises unchanged {full}; checks inside {len(J0.bad)} / {len(J1.bad)} bad {J1.bad[:2]}")
    for k,(q,x,o) in sorted(J1.ck.items()): print('   ',k,':',q,'times, bit for bit',o)
    print(f'[codec {dev}]','PASS' if ok else 'FAIL',flush=True);return ok
# ---------------------------------------------------------------- the kernel
def shim():
    import attn179k as M;X=[*zip(M._C,M._T)];run=T.RUN;A='struct Arg { '+' '.join((f'const {c}* {x};' if k<M.NC else f'float* {x};') for k,(c,x) in enumerate(X))+' float sc, i2, i3, i4; int nst, nkv, nb; }; static Arg A; static int RN;\n';c=', '.join('A.'+x for _,x in X)+', A.sc, A.i2, A.i3, A.i4, A.nst, A.nkv, A.nb'
    s=T.SH+M.BODY+A+'static void body() { int me = cur; threadIdx.x = me; pkc_split('+c+'); fin[me] = 1; swapcontext(&ctx[me], &mainc); }\n'+run[run.index('extern "C"'):];d='/tmp/shim179k_'+hashlib.md5(s.encode()).hexdigest()[:10];so=d+'.so'
    if not os.path.exists(so): open(d+'.cpp','w').write(s);subprocess.run(['g++','-O2','-std=c++17','-ffp-contract=off','-mfma','-mf16c','-w','-shared','-fPIC','-o',so+f'.{os.getpid()}',d+'.cpp'],check=True);os.replace(so+f'.{os.getpid()}',so)
    lib=ctypes.CDLL(so);n=len(X);F=ctypes.c_float;I=ctypes.c_int
    class Arg(ctypes.Structure): _fields_=[(f'p{k}',ctypes.c_void_p) for k in range(n)]+[('sc',F),('i2',F),('i3',F),('i4',F),('nst',I),('nkv',I),('nb',I)]
    def f(*a): assert all(x.is_contiguous() for x in a[:n]);z=Arg(*[x.data_ptr() for x in a[:n]],*a[n:n+7]);rc=lib.run163(ctypes.byref(z),a[0].shape[0],a[n+7],1);assert rc==0,('threads left waiting',rc)
    M.SHIM[0]=f
def mixed(big):
    """rows: kind, prompt, more tokens, events at the prompt's end"""
    rs=np.random.RandomState(2);m=lambda c:[(i,int(w)) for i,w in enumerate(rs.choice(c,64)) if w<4];return [('Tab',90,20,()),('Tab',128,0,()),('Tab',129,60,m([3])),('Tab',300,90,m([4,3,2])),('Tab',big*128+77,140,m([4,3,2])),('Tab',big*64,30,m([2])),('PMK',128,5,()),('PMK',600,60,[(z,int(w)) for z,w in enumerate(rs.choice([4,3,2],8)) if w<4]),('PMK',2200,11,[(z,2) for z in range(8)]),('SPs3',1000,40,()),('SPs2',500,150,())]
def fill(big,dev):
    S=mixed(big);P=Pair(len(S),max(big,18)+4,dev)
    for r,(k,p,n,U) in enumerate(S): P.new(r,k[:3],p,U,int(k[3:] or 2),False)
    for t in range(max(x[2] for x in S)): P.step([r for r,x in enumerate(S) if t<x[2]],{},False)
    for a in ATT:      # the slot of the token being written: the same in both
        for w in('wk','wv'):
            for r in range(P.N): n=int(P.E[0].lens[r])%256;getattr(P.E[1].cache.layers[a],w)[r][:,n]=getattr(P.E[0].cache.layers[a],w)[r][:,n]
    bad=sum(P.cmp(r) for r in range(P.N));assert not bad,('stored values differ',bad);return S,P
def values(S,P,tag,lim,layers=(3,31),sc=.0156):
    """the next step's attention, every row: relative errors against fp64 dense on the BF16 values, and against the BF16 path"""
    dev=P.dev;N=P.N;gn=torch.Generator(device=dev).manual_seed(11);rel=lambda x,y:float((x.double()-y.double()).norm()/y.double().norm());o=[];l=P.E[0].lens;d=P.g0['J'].a2.clone();meta=torch.tensor([[3,3,1024]]*N,dtype=torch.int32,device=dev);ns_=-(-P.NB*128//1024)
    for i in layers:
        y0,y1=(e.cache.layers[i] for e in P.E);q=torch.randn(N,16,256,generator=gn,device=dev);D_=[]
        for r in range(N):
            b=int(d[r])//128;p=torch.arange(b*128,int(l[r])+1,device=dev)%256;k,v=(torch.cat([P.g0['oget'](i,r,ro,0,b),w[r][:,p]],1).double() for ro,w in(('K',y0.wk),('V',y0.wv)));u=q[r].double().view(4,4,256)@k.transpose(1,2)*sc;f=2/u.std(-1).view(16,1);q[r]*=f.float();D_.append((k,v,128*b))
        a=P.g1['attend'](q,y1,meta,d,l,sc,ns_);c=P.g0['attend'](q,y0,meta,d,l,sc,ns_)
        for r,(k,v,m) in enumerate(D_): w=torch.softmax(q[r].double().view(4,4,256)@k.transpose(1,2)*sc,-1);x=(w@v).reshape(16,256);o.append((r,rel(a[r],x),rel(c[r],x),rel(a[r],c[r]),float(w[...,:m].sum(-1).mean())))
    M=lambda k,z=None:max(x[k] for x in o if z is None or z(S[x[0]][0]));ok=all(x[1]<lim for x in o) and all(x[4]>.05 for x in o if int(d[x[0]]));print(f'[{tag}] {N} rows, layers {layers}: packed kernel against dense fp64 {M(1):.1e} (tables {M(1,lambda k:k=="Tab"):.1e}, PM-KVQ {M(1,lambda k:k=="PMK"):.1e}, static {M(1,lambda k:k[:3]=="SPs"):.1e}); BF16 path against dense {M(2):.1e}; packed against BF16 path {M(3):.1e}; limit {lim:.0e}; weight on stored blocks {[round(x[4],2) for x in o[:N]]}','PASS' if ok else 'FAIL',flush=True);return ok
def twins(*G):
    for g in G: g['KN'].update(split=g['st_split'],ring=g['st_ring'],merge=g['st_merge'])
def kernel(): shim();S,P=fill(18,'cpu');twins(P.g0,P.g1);return values(S,P,'kernel, host build',2e-5,(3,19))
def build():
    import attn179k as M,sysconfig;from torch.utils.cpp_extension import include_paths;t=time.time();m=M.mod();assert hasattr(m,'pkc_split_launch');print(f'[build] load_inline for {os.environ["TORCH_CUDA_ARCH_LIST"]}: {time.time()-t:.0f} s');f='/tmp/res179k.cu';open(f,'w').write(M.HEAD+M.BODY+M.LAUNCH)
    r=subprocess.run(['nvcc','-c','-O3','-std=c++17','-arch=sm_89','-Xptxas','-v','-o','/tmp/res179k.o',f,'-I'+sysconfig.get_paths()['include']]+['-I'+p for p in include_paths()],capture_output=True,text=True);z=[x.strip() for x in(r.stderr+r.stdout).splitlines() if 'registers' in x or 'error' in x or 'stack' in x];print('\n'.join(z[-8:]));return r.returncode==0
# ---------------------------------------------------------------- the drivers
def one(a,f,o,packed):
    """test179.one9 with or without the store. ref179 holds every looked token in both"""
    import test179 as X;os.environ['RF_BASE']='refill179w.py'      # it takes joint179f too
    if a=='f': X.PT.update(G79a60='/SSD/actquant_rloop/E-0194/G79a60.pt');e0=X.env;X.env=lambda S:(e0(S),os.environ.update(E191_CMP='ZERO'))
    if packed: shim()
    if packed or a=='f':
        def load(S): M=__import__('refill179k' if packed else 'refill179w');d=S['driver'];M.RF.driver=d;M.plan(S);t,F=M.text(d);g=vars(M);g.update(__name__='refill179_driver',__file__=F);exec(compile(t,d,'exec'),g);M.setup(g);return M,g
        X.load=load
    X.after=lambda g,a:0;X.one9(a,f,o)
def run(A_):
    import test179 as X;W=os.environ.get('T179_DIR','/tmp/test179k');os.makedirs(W,exist_ok=True);V=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');V.pop('RF_SAVE',None);P=[];ok=True
    for a in A_:
        D=X.spec3('s' if a=='f' else a)
        if a=='f': import mk179;gb=96+sum(mk179.c(v) for v in json.load(open(HERE+'/wid179g.json'))['G79a60']);D.update(plan='G79a60',pb=gb,codec='nearest',driver='joint179f');[x['meta'].update(state=gb,M=x['meta']['M']+(gb-mk179.PB)*(x['meta']['M']<1<<40)) for x in D['rows']]
        json.dump(dict(D,mf=3),open(f'{W}/{a}.json','w'))
        for k in(0,1): o=f'{W}/{a}_{"bk"[k]}.jsonl';[os.remove(z) for z in glob.glob(o+'*')];P.append((a,k,o,subprocess.Popen([sys.executable,'-u',__file__,'one',a,f'{W}/{a}.json',o,str(k)],stdout=open(o+'.log','w'),stderr=subprocess.STDOUT,env=V)))
    for a,k,o,q in P:
        if q.wait(): ok=False;print('[run] FAIL',a,'packed' if k else 'BF16','\n'+'\n'.join(l[:900] for l in open(o+'.log').read().splitlines()[-18:]),flush=True)
        elif k: [print('   ',l[:330]) for l in open(o+'.log').read().splitlines() if '[pkv179k]' in l or 'check pkv179k' in l or 'check w179' in l or 'attention against dense' in l or 'CHECKS' in l]
    for a in A_:
        o=[f'{W}/{a}_{c}.jsonl' for c in 'bk']
        if not all(os.path.exists(z+'.dig.json') for z in o): ok=False;continue
        X.K.check(f'{W}/{a}.json',o[1]);bad,n,nz,le,_=X.cmp(f'{W}/{a}.json',*o);ok&=not bad;i=json.load(open(o[1]+'.info.json'))['refill'];print(f"[run] {X.DR.get(a,'joint179f')}: packed = BF16 arena: tokens {le}, {n} states and caches, {nz} record arrays, ended by full memory {sum(v>0 for v in i['full'])}:",'the same PASS' if not bad else f'FAIL {bad[:8]}',flush=True)
    return ok
def given():
    """after 'run j': its texts given as history (mk179k.py forced), packed, in 4 slots: the same tokens, every row to its last given token"""
    import test179 as X;W=os.environ.get('T179_DIR','/tmp/test179k');D=json.load(open(W+'/j.json'));G=[json.loads(l) for l in open(W+'/j_k.jsonl')];o=W+'/j_g.jsonl';[os.remove(z) for z in glob.glob(o+'*')];[x.update(hist=g['gen'],t_b=len(g['gen']),n_end=len(g['gen'])) for x,g in zip(D['rows'],G)];json.dump(dict(D,mf=4),open(W+'/jg.json','w'))
    r=subprocess.run([sys.executable,'-u',__file__,'one','j',W+'/jg.json',o,'1'],stdout=open(o+'.log','w'),stderr=subprocess.STDOUT).returncode
    if r: print('\n'.join(l[:900] for l in open(o+'.log').read().splitlines()[-15:]));return False
    X.K.check(W+'/jg.json',o);H=[json.loads(l) for l in open(o)];ok=all(a['gen']==b['gen'] and a['st']==b['st'][-len(a['st']):] for a,b in zip(H,G));print('[given]',len(H),'rows with given text: tokens and the last 16 step records as in the free run',ok);return ok
if __name__=='__main__':
    if sys.argv[1]=='one': one(*sys.argv[2:5],int(sys.argv[5]));sys.exit()
    ok=True;v=sys.argv[1:];R=[a for a in v if a in 'jpsuf'];v=[a for a in v if a not in 'jpsuf']
    for a in v: t=time.time();z=dict(codec=codec,kernel=kernel,build=build,given=given,run=lambda:run(R or list('jp')))[a]();ok&=bool(z);print(f'== {a} {"PASS" if z else "FAIL"} {time.time()-t:.0f} s',flush=True)
    print('test179k','PASS' if ok else 'FAIL');sys.exit(not ok)
