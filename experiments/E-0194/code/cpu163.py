"""cpu163.py (step 163): CPU tests of pkv163.py / attn163.py (body: cpu163.sh, through gs14cpu.sh)
  codec    pack > unpack = the BF16 values of the present driver, bit for bit, 4 / 3 / signed 2 bit, K and V; the driver's own hput / hdown / write on its BF16 arena against this store's under random schedules (4 > 3 > 2, any block, any order), every block after every change
  alloc    random schedules over many rows with resets: every page in one block or free, bytes = ledger, table on the device = the host's; a full pool raises and changes nothing; a schedule that filled the pools once fits again after resets in any order (no fragmentation)
  ledger   needs(): the real rows of specs s159 and s144 through the driver's Row; most bytes held at any moment <= the cap; capacity really allocated
  kernel   the CUDA source of attn163.py itself, built with g++ and run with one fibre a thread, + torch twins of window and merge, against a dense softmax and the BF16 path
  family   every driver text of the family takes the store and compiles (refill162.py too)
  gdry     gpu163.py run through on the CPU
  build    the real CUDA build (nvcc, all architectures of the environment), registers and stack"""
import os,sys,json,types,ctypes,subprocess,hashlib,time,numpy as np,torch
HERE=os.path.dirname(os.path.abspath(__file__));SD='/SSD/actquant_rloop/E-0191/specs/';ATT=list(range(3,32,4));BF=torch.bfloat16
torch.set_grad_enabled(False)
def ns(packed,spec='s159'):
    """names of the present driver (joint159.py's text), as it is or on the packed store; nothing is installed"""
    import joint159,pkv163;a=sys.argv;sys.argv=['joint159.py','--spec',SD+spec+'.json','--out','/tmp/x163'];t,F=joint159.text();g=dict(__name__='drv163',__file__=F)
    try: exec(compile(pkv163.adapt(t) if packed else t,'drv163','exec'),g)
    finally: sys.argv=a
    return g
class Row0:
    def __init__(s,b): s.b=b;s.slot=list(range(len(b)));s.j='HKs'
def setup(g,N,NB,dev,cap=None):
    J=g['J'];J.T2=NB*128;J.led={};J.rows=[dict(group=f't{r}') for r in range(N)];J.bad=[];J.pq={};J.ck={};J.sh={};J.a2=torch.zeros(N,dtype=torch.long,device=dev);J.dr=torch.zeros_like(J.a2);J.meta2=torch.tensor([[16,16,J.T2]]*N,dtype=torch.int32,device=dev)
    if cap: import pkv163;pkv163.names(g);J.ov=pkv163.Store(ATT,N,NB,cap,dev)
    else: J.ov={i:tuple(torch.zeros(N,4*256*J.T2*2,dtype=torch.uint8,device=dev) for _ in 'KV') for i in ATT}
    g['CHK']=False;return types.SimpleNamespace(att=ATT,dev=dev)
def data(gn,n,dev):
    """[4, n, 256] BF16, channels of unequal size and mean, as joint144.data"""
    f=lambda *s:torch.randn(*s,generator=gn,device=dev);return ((f(4,n,256)*f(4,1,256).mul(.7).exp()*f(4,n,1).mul(.3).exp()+1.5*f(4,1,256))).to(BF)
def codec(dev='cpu',rounds=60,quiet=False):
    g0,g1=ns(False),ns(True);N,NB=3,12;e0,e1=setup(g0,N,NB,dev),setup(g1,N,NB,dev,(200,40,40));gn=torch.Generator(device=dev).manual_seed(1);rs=np.random.RandomState(0);st=g1['J'].ov;L=[Row0([]) for _ in range(N)];g0['J'].led=g1['J'].led=dict(enumerate(L));n=[0]*8;bad=[]
    def cmp(r,b,what):
        for i in ATT:
            for role in 'KV':
                x,y=g0['oget'](i,r,role,b,b+1),g1['oget'](i,r,role,b,b+1);n[0]+=1;k=int((x!=y).sum())
                if k: n[1]+=k;bad.append((r,b,role,i,what,k)) if what!=2 else n.__setitem__(2,n[2]+1);n[3]=max(n[3],float((x.float()-y.float()).norm()/x.float().norm()))
    for q in range(rounds):
        r=int(rs.randint(N));B=L[r].b;low=[b for b in range(len(B)) if B[b]>2]
        if len(B)>4 and rs.rand()<.15: st.reset(r);B.clear();L[r].slot=[];[t[z][r].zero_() for t in g0['J'].ov.values() for z in(0,1)];n[6]+=1      # slot refill
        elif len(B)<NB and (rs.rand()<.45 or not low):
            k=int(min(NB-len(B),rs.randint(1,4)));w=int(rs.choice([4,3,2],p=[.6,.25,.15]));b=len(B);X={(i,ro):data(gn,128*k,dev) for i in ATT for ro in 'KV'}
            for g in(g0,g1):
                for ro in 'KV':
                    if w==2: g['write'](ATT,r,ro,b,torch.stack([X[i,ro] for i in ATT]),True,'window')
                    else: [g['hput'](r,i,ro,b,X[i,ro],w,True) for i in ATT]
            B+=[w]*k;L[r].slot=list(range(len(B)));[cmp(r,z,w) for z in range(b,b+k)];n[4]+=k
        elif low:
            b=int(rs.choice(low));w=B[b]-1
            for g,e in((g0,e0),(g1,e1)): g['hdown'](e,r,b,w,True)
            B[b]=w;n[5]+=1;cmp(r,b,w);[cmp(r,z,B[z]) for z in(b-1,b+1) if 0<=z<len(B)]
        g0['J'].a2[r]=g1['J'].a2[r]=128*len(B);st.audit()
    for r in range(N): [cmp(r,b,L[r].b[b]) for b in range(len(L[r].b))]
    J0,J1=g0['J'],g1['J'];pq=max([float(((J0.pq[k]-J1.pq[k]).abs()/J0.pq[k].abs()).max()) for k in J0.pq] or [0]);assert set(J0.pq)==set(J1.pq)
    print(f'[codec {dev}] blocks written {n[4]}, lowered {n[5]}, rows reset {n[6]}; {n[0]} comparisons of a block (one layer, one role) with the BF16 arena of the present driver: 4 and 3 bit differ in {len(bad)}, signed 2 bit in {n[2]} (values that differ {n[1]}, largest relative error {n[3]:.1e}); error sums of the lowerings differ by {pq:.1e}; checks inside the driver {len(J0.bad)} / {len(J1.bad)} bad {J1.bad[:3]}')
    for k,(c,e,o) in sorted(J1.ck.items()):
        if '=' in k: print('   ',k,':',c,'times, bit for bit',o)
    ok=not bad and not J1.bad and not J0.bad and pq<1e-6 and n[5]>8 and n[6]>0 and (n[1]==0 if dev=='cpu' else n[3]<4e-3);print(f'[codec {dev}]','PASS' if ok else 'FAIL');return ok,g0,g1
def alloc():
    import pkv163 as K;rs=np.random.RandomState(3);N,NB=20,64;A2=[0];st=K.Store([0],N,NB,(1500,800,300),'cpu');full=0;peak=0
    def rnd(n):
        nonlocal full,peak
        for _ in range(n):
            r=int(rs.randint(N));w=st.width(r);k=int((w>0).sum());low=np.nonzero(w>2)[0];x=rs.rand()
            if x<.02: st.reset(r)
            elif x<.55 and k<NB:
                q=int(min(NB-k,rs.randint(1,5)));v=int(rs.choice([2,3,4]));keep=(st.h.copy(),[list(f) for f in st.free])
                try: st.ensure(r,k,q,v)
                except K.Full: full+=1;assert (st.h==keep[0]).all() and st.free==keep[1]
            elif len(low):
                b=int(rs.choice(low));v=int(rs.randint(2,w[b]))
                try: st.lower(r,b,v)
                except K.Full: full+=1
            assert int(st.by.sum())==sum(int((st.h[...,0]==v).sum())*K.bb(v)//8 for v in(2,3,4));peak=max(peak,int(st.by.sum()))
    for _ in range(20): rnd(500);st.audit()
    # fragmentation: fill to the last page, free in random order, fill again in another shape
    for t in range(30):
        for r in rs.permutation(N):
            for a in st.values(): a[0][int(r)]=0;a[1][int(r)]=0      # = refill162.renew
        assert [len(f) for f in st.free]==list(st.cap);left=st.cap[0];r=b=0;c=0
        while left>=2 and c<st.cap[1]:
            v=int(min(left,rs.choice([2,3,4])));v=v if left-v!=1 else (v-1 if v>2 else v+1 if left>=3 else v)
            if v==2 and not st.free[2]: v=3 if left>=3 else 0
            if not v: break
            if b==NB: r+=1;b=0
            if r==N: break
            st.ensure(r,b,1,v);left-=v;b+=1;c+=1
        assert len(st.free[0])==left;st.audit()
    print(f'[alloc] 10000 random steps with resets on 20 rows: pages whole, bytes = sum of block sizes after every step; refused when full {full} times without a change; 30 refills after resets used every code page (left {left}) PASS');return full>0 and left<=1
def ledger():
    import pkv163 as K;ok=True
    for sp in('s159','s144'):
        g=ns(True,'s159') if sp=='s159' else gl;S=json.load(open(SD+sp+'.json'));rows=S['rows'];pb,xb=S['pb'],S['ub'];HB=g['HB'];Rw=g['Row'];nd=[];o=[]
        cost=lambda b:b*2048+256+(1024 if b==2 else 256)+8*264;c1,c2=[cost(8)]*768,[cost(b) for b in json.load(open(os.path.join(HERE,'wid158.json')))['HX1017']];assert (96+sum(c1),96+sum(c2))==(xb,pb);import joint158 as D
        for x in rows:
            j=x['meta']['j'];p=len(x['prompt_ids'])
            mk=lambda:(D.tabrow(Rw,c1,c2,K_WIN,HB)(K.tgt(p),x['meta']['M'],p,x['meta']['tab']) if j=='Tab' else Rw(j,K.tgt(p),x['meta']['M'],p))
            if j not in('Tab',)+tuple(g['HK']): continue
            m=K.needs(mk(),p,p+x['n_end']);nd.append(m);L=mk();b=m@np.array([K.CP,K.SP,K.XP]);top=sum(HB(j,w) for w in L.b);cur=0
            if p in getattr(L,'tab',{}): L.act(p)
            for n in range(p+1,p+x['n_end']+1):
                k=K.tgt(n)-len(L.b)
                if k: L.add(k,n)
                t=sum(HB(j,w) for w in L.b);assert t==sum(K.bb(w) for w in L.b);top=max(top,t);L.mx=max(L.mx,L.now())
            if L.mx>x['meta']['M']: print('   over the cap',j,p,L.mx,x['meta']['M'],[L.b.count(w) for w in(4,3,2)]);ok=False
            o.append((x['meta'].get('arm',j),p,top,int(b),x['meta']['M']-g['PB']-K_WIN))
        c=K.capacity(nd,len(nd));st=K.Store(ATT,2,4,c,'cpu');ok&=st.real()==st.held()['pools']==c[0]*K.CP+c[1]*K.SP+c[2]*K.XP
        print(f'[ledger] {sp}: {len(nd)} rows, pages {c} = {st.real()/2**20:.1f} MiB really allocated; a row: (arm, prompt, most KV bytes in the ledger, bytes of its pages, cap - end state - window)',o[:4],'... BF16 arena of these rows',f'{sum(32768*K_up(p+x["n_end"]) for x,p in((x,len(x["prompt_ids"])) for x in rows))/2**20:.0f} MiB');g=None
        gl=ns(True,'s159')
    print('[ledger]','PASS' if ok else 'FAIL');return ok
K_WIN=8388608
def K_up(e): return -(-(128*max((e+1-128)//128,1))//1024)*1024
# ---------------------------------------------------------------- the kernel on the host
SH=r'''
#include <ucontext.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define __device__
#define __forceinline__ inline
#define __global__ static
#define __launch_bounds__(x)
#define __shared__ static
#define __restrict__
struct bf16 { uint16_t v; }; struct half16 { uint16_t v; };
struct float4 { float x, y, z, w; }; static inline float4 make_float4(float a, float b, float c, float d) { float4 r = {a, b, c, d}; return r; }
static inline int f2i(float x) { int i; memcpy(&i, &x, 4); return i; } static inline float i2f(int i) { float x; memcpy(&x, &i, 4); return x; }
static inline float bf2f(bf16 x) { return i2f((int)((uint32_t)x.v << 16)); }
static inline float hf2f(half16 x) { _Float16 f; memcpy(&f, &x.v, 2); return (float)f; }
template <class T> static inline T __ldg(const T* p) { return *p; }
static inline float __fmul_rn(float a, float b) { return a * b; } static inline float __fadd_rn(float a, float b) { return a + b; }
#ifdef RECIP
#define STEP(x, inv, n) __fmul_rn(x, inv)
#else
#define STEP(x, inv, n) ((x) / (float)(n))
#endif
struct I3 { int x, y, z; }; static I3 blockIdx, threadIdx;
#define NT 128
static ucontext_t mainc, ctx[NT]; static int cur, fin[NT], cntw[NT / 32], genw[NT / 32], cntb, genb; static float slot[NT]; static char* stk;
static void yield_() { int me = cur; swapcontext(&ctx[me], &mainc); threadIdx.x = me; }
static void bar(int& c, int& g, int n) { int k = g; if (++c == n) { c = 0; g++; } while (g == k) yield_(); }
static inline void __syncwarp() { int w = cur / 32; bar(cntw[w], genw[w], 32); }
static inline void __syncthreads() { bar(cntb, genb, NT); }
static inline float __shfl_xor_sync(unsigned, float v, int k) { int me = cur; slot[me] = v; __syncwarp(); float r = slot[me ^ k]; __syncwarp(); return r; }
'''
RUN=r'''
struct Arg { const float *q, *qw; const int *ck, *cv; const short *sk, *sv, *xk; const int *tab, *gk, *gv; const int64_t* done; float *MO, *LO, *OO; float sc, i3, i4; int nst, nkv, nb; }; static Arg A; static int RN;
static void body() { int me = cur; threadIdx.x = me; if (RN) pkv_split<true>(A.q, A.qw, A.ck, A.cv, A.sk, A.sv, A.xk, A.tab, A.gk, A.gv, A.done, A.MO, A.LO, A.OO, A.sc, A.i3, A.i4, A.nst, A.nkv, A.nb); else pkv_split<false>(A.q, A.qw, A.ck, A.cv, A.sk, A.sv, A.xk, A.tab, A.gk, A.gv, A.done, A.MO, A.LO, A.OO, A.sc, A.i3, A.i4, A.nst, A.nkv, A.nb); fin[me] = 1; swapcontext(&ctx[me], &mainc); }
extern "C" int run163(Arg* a, int rows, int nsp, int rnd) {
    A = *a; RN = rnd; if (!stk) stk = (char*)malloc((size_t)NT << 17);
    for (int p = 0; p < rows * A.nkv; p++) for (int s = 0; s < nsp; s++) {
        blockIdx.x = p; blockIdx.y = s; cntb = genb = 0; memset(cntw, 0, sizeof cntw); memset(genw, 0, sizeof genw);
        for (int t = 0; t < NT; t++) { fin[t] = 0; getcontext(&ctx[t]); ctx[t].uc_stack.ss_sp = stk + ((size_t)t << 17); ctx[t].uc_stack.ss_size = 1 << 17; ctx[t].uc_link = &mainc; makecontext(&ctx[t], body, 0); }
        int left = NT, idle = 0; while (left) { int l0 = left; for (int t = 0; t < NT; t++) if (!fin[t]) { cur = t; threadIdx.x = t; swapcontext(&mainc, &ctx[t]); if (fin[t]) left--; } if (left == l0 && ++idle > 20000000) return 1; }
        if (cntb) return 2; for (int w = 0; w < NT / 32; w++) if (cntw[w]) return 3;
    }
    return 0; }
'''
def shim():
    import attn163 as T;s=SH+T.BODY+RUN;d='/tmp/shim163_'+hashlib.md5(s.encode()).hexdigest()[:10];so=d+'.so'
    if not os.path.exists(so): open(d+'.cpp','w').write(s);subprocess.run(['g++','-O2','-std=c++17','-ffp-contract=off','-mfma','-mf16c','-w','-shared','-fPIC','-o',so+f'.{os.getpid()}',d+'.cpp'],check=True);os.replace(so+f'.{os.getpid()}',so)
    lib=ctypes.CDLL(so);PF=ctypes.c_void_p
    class Arg(ctypes.Structure): _fields_=[(f'p{i}',PF) for i in range(14)]+[('sc',ctypes.c_float),('i3',ctypes.c_float),('i4',ctypes.c_float),('nst',ctypes.c_int),('nkv',ctypes.c_int),('nb',ctypes.c_int)]
    def f(*a): t=[x.contiguous() for x in a[:14]];assert all(x.data_ptr()==y.data_ptr() for x,y in zip(t,a));A=Arg(*[x.data_ptr() for x in t],a[14],a[15],a[16],a[17],a[18],a[19]);rc=lib.run163(ctypes.byref(A),a[0].shape[0],a[20],a[21]);assert rc==0,('threads left waiting',rc)
    T.SHIM[0]=f
def filled(g0,g1,N,NB,dev,sched,cap):
    """the same blocks in both stores: sched[r] = width of every block, reached 4 > 3 > 2 from exact values; windows full of data"""
    e0,e1=setup(g0,N,NB,dev),setup(g1,N,NB,dev,cap);gn=torch.Generator(device=dev).manual_seed(7);L=[Row0([]) for _ in range(N)];g0['J'].led=g1['J'].led=dict(enumerate(L));lens=[]
    for r in range(N):
        B=sched[r]
        if B:
            X={(i,ro):data(gn,128*len(B),dev) for i in ATT for ro in 'KV'}
            for g in(g0,g1): [g['hput'](r,i,ro,0,X[i,ro],4,False) for ro in 'KV' for i in ATT]
        L[r].b=list(B);L[r].slot=list(range(len(B)))
        for b,w in enumerate(B):
            for v in range(3,w-1,-1): g0['hdown'](e0,r,b,v,False);g1['hdown'](e1,r,b,v,False)
        g0['J'].a2[r]=g1['J'].a2[r]=128*len(B);lens.append(128*len(B)+128+(37*r+11)%128)
    Ly={i:types.SimpleNamespace(li=i,nkv=4,D=256,Tcap=1024,wk=torch.stack([data(gn,256,dev) for _ in range(N)]),wv=torch.stack([data(gn,256,dev) for _ in range(N)]),ak=torch.zeros(N,4*256*1024*3//8+4*256*8*4,dtype=torch.uint8,device=dev),av=torch.zeros(N,4*256*1024*3//8+4*256*8*4,dtype=torch.uint8,device=dev)) for i in ATT}
    return Ly,torch.tensor([128*len(b) for b in sched],device=dev),torch.tensor(lens,device=dev),gn
def exact(g,i,role,r,n):
    """decoded values of blocks 0 .. n - 1 of the packed store in fp64, signed code NOT rounded to BF16"""
    import pkv163 as K;st=g['J'].ov;o=st.get(role,[i],r,0,n)[0].double();a=st.li[i]
    for b in np.nonzero(st.width(r)[:n]==2)[0]:
        e=st.h[r,b];H,D=4,256;R=D if role=='K' else 128;c=st.C[role][a][st.ints(e[1:3])].reshape(2,H,R,-1).permute(1,2,0,3).flatten(2);q=K.vals2(c).double();f=st.S[role][a][int(e[5])].view(torch.float16).double();s=st.X[a][int(e[6])].view(torch.float16).double().view(H,1,128) if role=='K' else f[1024:].view(H,1,D)
        y=(q*f[:H*R].view(H,R,1)+f[H*R:2*H*R].view(H,R,1))*s;y=y.transpose(1,2) if role=='K' else y;h=K.G['EF'].HP.hadamard(D,y.device).double().sign()/16;o[:,b*128:b*128+128]=((y@h)*K.sgn(st.sg[role][a,r,b]).double())@h
    return o
def compare(g0,g1,Ly,done,lens,gn,dev,sc=.0625/4,layers=(3,31),meta=None):
    """-> per row and layer: packed against fp64 on its own exact values; packed against the BF16 path; BF16 values against exact values in fp64"""
    N=len(done);out=[];rel=lambda x,y:float((x.double()-y.double()).norm()/y.double().norm());meta=torch.tensor([[3,3,1024]]*N,dtype=torch.int32,device=dev)
    for i in layers:
        q=torch.stack([Ly[i].wk[r][:,[(int(lens[r])-k)%256 for k in range(4)]].float().reshape(16,256) for r in range(N)]);q=q.std((1,2),keepdim=True)*torch.randn(q.shape,generator=gn,device=dev)+.1*q
        for r in range(N):      # scores of every query with standard deviation 2 over blocks and window: the weight lies on all of them
            k=torch.cat([g0['oget'](i,r,'K',0,int(done[r])//128).float(),Ly[i].wk[r].float()],1);q[r]*=(2/((q[r].view(4,4,256)@k.transpose(1,2)*sc).std(-1))).view(16,1)
        ns_=-(-g0['J'].T2//1024);a=g1['attend'](q,Ly[i],meta,done,lens,sc,ns_);b=g0['attend'](q,Ly[i],meta,done,lens,sc,ns_)      # the engine's own count of parts, never below the second arena's
        for r in range(N):
            n=int(done[r])//128;p=torch.arange(n*128,int(lens[r])+1,device=dev)%256;w=lambda ro:(Ly[i].wk if ro=='K' else Ly[i].wv)[r][:,p].double();f=lambda k,v:(torch.softmax(q[r].double().view(4,4,256)@k.transpose(1,2)*sc,-1)@v).reshape(16,256);ex=f(*(torch.cat([exact(g1,i,ro,r,n),w(ro)],1) for ro in 'KV'));bf=f(*(torch.cat([g0['oget'](i,r,ro,0,n).double(),w(ro)],1) for ro in 'KV'));mass=float(torch.softmax(q[r].double().view(4,4,256)@torch.cat([exact(g1,i,'K',r,n),w('K')],1).transpose(1,2)*sc,-1)[...,:n*128].sum(-1).mean()) if n else 0.
            out.append((i,r,rel(a[r],ex),rel(a[r],b[r]),rel(bf,ex),rel(b[r],bf),mass))
    return out
def verdict(o,sched,tag):
    """exact: 2e-5 = fp32 sums over some thousand terms; BF16 path: rows without a 2-bit block 2e-5 (same values in, other order of sums); with them at most twice what the last BF16 digit itself does to the output, + 2e-5"""
    ok=True;two=lambda r:2 in sched[r]
    for k in(False,True):
        z=[x for x in o if two(x[1])==k]
        if z: print(f'[{tag}] rows {"with" if k else "without"} signed 2-bit blocks: packed kernel against fp64 on the same codes {max(x[2] for x in z):.1e}; against the BF16 path {max(x[3] for x in z):.1e}; the last BF16 digit alone, fp64 {max(x[4] for x in z):.1e}; BF16 path against fp64 on its values {max(x[5] for x in z):.1e}; mass on the blocks {min(x[6] for x in z):.2f} to {max(x[6] for x in z):.2f}')
    ok&=all(x[6]>.05 for x in o if sched[x[1]])      # else the test would only see the window (one block of 128 beside 255 window tokens gets .17)
    print(f'[{tag}] weight on the blocks, row by row:',[round(x[6],3) for x in o])
    for i,r,e,b,l,f,m in o: ok&=e<2e-5 and b<(2*l+2e-5 if two(r) else 2e-5)
    return ok
def kernel():
    shim();g0,g1=ns(False),ns(True)
    for g in(g0,g1): g['KN'].update(split=g['st_split'],ring=g['st_ring'],merge=g['st_merge'])
    rs=np.random.RandomState(2);S=[[],[4],[3,3],[2],[4,3,2],[int(x) for x in rs.choice([4,3,2],21)]];ok=True
    for rnd in '10':
        os.environ['PKV163_ROUND']=rnd;Ly,d,l,gn=filled(g0,g1,6,24,'cpu',S,(120,40,30));t=time.time();o=compare(g0,g1,Ly,d,l,gn,'cpu',layers=(3,));v=verdict(o,S,f'kernel round {rnd}')
        if rnd=='0': v=all(x[2]<2*x[4]+4e-3 and x[3]<8e-3 and (x[6]>.05 or not S[x[1]]) for x in o)      # folded: 4 / 3 bit values are not rounded either
        print(f'[kernel round {rnd}] {time.time()-t:.0f} s','PASS' if v else 'FAIL');ok&=v
    os.environ['PKV163_ROUND']='1';return ok
def build():
    import attn163 as T;t=time.time();m=T.mod();assert hasattr(m,'pkv_split_launch');print(f'[build] load_inline for {os.environ["TORCH_CUDA_ARCH_LIST"]}: {time.time()-t:.0f} s');from torch.utils.cpp_extension import include_paths;f='/tmp/res163.cu';open(f,'w').write(T.HEAD+T.BODY+T.LAUNCH);import sysconfig
    r=subprocess.run(['nvcc','-c','-O3','-std=c++17','-arch=sm_89','-Xptxas','-v','-o','/tmp/res163.o',f,'-I'+sysconfig.get_paths()['include']]+['-I'+p for p in include_paths()],capture_output=True,text=True);z=[x.strip() for x in(r.stderr+r.stdout).splitlines() if 'registers' in x or 'Function properties' in x or 'Compiling entry' in x or 'error' in x or 'stack' in x];print('\n'.join(z[-12:]));return r.returncode==0
def family():
    """the drivers whose text takes the store, refill162.py among them"""
    import importlib,pkv163 as K
    for n,a in(('joint145',()),('joint148',()),('joint152',()),('joint158',()),('joint159',()),('joint159b',()),('joint161',()),('refill162',('joint159',)),('refill162',('joint144',))):
        s=open(os.path.join(HERE,n+'.py')).read();t=K.adapt(importlib.import_module(n).text(*a)[0]);compile(t,n,'exec');assert t.count('    BN.main()\n    finish(out)\n')==1 and sum(s.count(f'_t,__file__={q};') for q in('text()','text(RF.driver)'))==1,n;print('[family]',n,*a,'takes the store')
    return True
def gdry():
    """gpu163.py's own code on the CPU: small sizes, host build of the kernel, torch twins, no clock"""
    import gpu163 as M;shim();M.dev='cpu';torch.cuda.synchronize=lambda *a:None;g0,g1=ns(False),ns(True)
    for g in(g0,g1): g['KN'].update(split=g['st_split'],ring=g['st_ring'],merge=g['st_merge'])
    def tm(f): f();return 1.,0.
    M.tm=tm;v=M.values(g0,g1);w=M.speed(g0,g1,((3,2048),(2,3072)));M.lowering(g0,g1);return v and w
if __name__=='__main__':
    ok=True
    for a in sys.argv[1:]: t=time.time();v=dict(codec=lambda:codec()[0],alloc=alloc,ledger=ledger,kernel=kernel,build=build,family=family,gdry=gdry)[a]();ok&=bool(v);print(f'== {a} {"PASS" if v else "FAIL"} {time.time()-t:.0f} s',flush=True)
    print('cpu163','PASS' if ok else 'FAIL');sys.exit(not ok)
