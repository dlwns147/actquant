"""cpu164p.py (step 164): CPU tests of pkv164.py / attn164.py (body: cpu164p.sh, through gs14cpu.sh)
  spec     c164p, s164p = c164, s164 without rows that lower single blocks (arm B; in c164p its place is taken by a unit row that goes to 3 bit at once, then to 2 bit in two halves)
  codec    joint164.py's own hput / unew / down on its BF16 arena against this store's, random events on random units, via3 too, resets: every unit after every step, bit for bit; pieces of 64 = pieces of 7
  alloc    random schedules over many rows: pages whole, bytes = ledger, a full pool raises and changes nothing, no fragment after resets
  ledger   needs() over the unit rows of s164p and of f164_NN: most bytes ever stored = the ledger's most
  kernel   the CUDA source built with g++, twins of window (fp32) and merge, against fp64 and the BF16 path, a width a unit
  family   adapt() on joint164.py and joint164m.py
  gdry     gpu164p.py on the CPU    build   the CUDA build, registers"""
import os,sys,json,types,ctypes,subprocess,hashlib,time,numpy as np,torch
import cpu163 as T
torch.set_grad_enabled(False);ATT,SD,BF,HERE=T.ATT,T.SD,T.BF,T.HERE;A2=lambda L:[(l,h) for l in range(8) for h in range(4)]
def ns(packed,spec='s164p'):
    import joint164,pkv164;a=sys.argv;sys.argv=['joint164.py','--spec',SD+spec+'.json','--out','/tmp/x164'];t,F=joint164.text();g=dict(__name__='drv164',__file__=F)
    try: exec(compile(pkv164.adapt(t) if packed else t,'drv164','exec'),g)
    finally: sys.argv=a
    return g
def setup(g,N,NB,dev,cap=None):
    e=T.setup(g,N,NB,dev)
    if cap: import pkv164;g['J'].ov={};pkv164.names(g);g['J'].ov=pkv164.Store(ATT,N,NB,cap,dev)
    return e
class U0:
    """what the driver's functions read of a ledger row"""
    unit=True;h=True;j='Tab'
    def __init__(s,via3=False): s.b=[];s.slot=[];s.u=[4]*64;s.wu=list(s.u);s.via3=via3;s.ev=[]
    def act(s,L):
        """L: [(unit, width)] -> ev as joint164's Unit.act"""
        q={}
        for i,w in L:
            while s.u[i]>w: s.u[i]-=1;q.setdefault((s.u[i],'KV'[i//32],i%32//4),[]).append(i%4)
        s.ev=[(ro,l,sorted(h),w) for (w,ro,l),h in sorted(q.items(),key=lambda v:(-v[0][0],v[0][1],v[0][2]))]
    def grow(s,n=1): s.b+=[max(s.u)]*n;s.slot=list(range(len(s.b)))
def step(g,e,r,L,X,L_,chk):
    """one new block (X[role] = [layer] of [4, 128, 256]) and the events L_, in the order of the driver, old and new"""
    b=len(L.b);L.wu=list(L.u);L.grow();L.act(L_);g.get('uold') and g['uold'](e,r,L,b,chk)
    for ro in 'KV': g['unew'](e,r,ro,b,X[ro],L,chk)
    g['down'](e,r,L,chk)
CAP=lambda N,NB:(N*NB*256,N*NB*64,N*NB*32)
def codec(dev='cpu',rounds=40):
    g0,g1=ns(False),ns(True);N,NB=2,10;e0,e1=setup(g0,N,NB,dev),setup(g1,N,NB,dev,CAP(N,NB));gn=torch.Generator(device=dev).manual_seed(1);rs=np.random.RandomState(0);st=g1['J'].ov;n=[0]*6;bad=[];big=0.;LL=[{},{}];wd={}
    for g,D_ in((g0,LL[0]),(g1,LL[1])): g['J'].led=D_
    def cmp(r):
        nonlocal big
        L=LL[1][r]
        for l,i in enumerate(ATT):
            for ro in 'KV':
                x,y=(g['oget'](i,r,ro,0,len(L.b)) for g in(g0,g1))
                for h in range(4):
                    w=L.u[32*(ro=='V')+4*l+h];k=int((x[h]!=y[h]).sum());n[0]+=1;wd[w]=wd.get(w,0)+1
                    if k: n[1 if w>2 else 2]+=1;big=max(big,float((x[h].float()-y[h].float()).norm()/x[h].float().norm()));w>2 and bad.append((r,ro,l,h,w,k))
    def new(r):
        v=bool(rs.rand()<.4);k=int(rs.randint(1,4));X={(i,ro):T.data(gn,128*k,dev) for i in ATT for ro in 'KV'}
        for g,D_,e in((g0,LL[0],e0),(g1,LL[1],e1)):
            D_[r]=U0(v);D_[r].grow(k);[g['hput'](r,i,ro,0,X[i,ro],4,True) for ro in 'KV' for i in ATT]
        ev(r,None)
    def ev(r,X):
        u=LL[1][r].u;c=[i for i in range(64) if u[i]>2];m=int(rs.choice([0,1,3,10,64],p=[.2,.2,.25,.25,.1]));L_=[(int(i),int(rs.randint(2,u[i]))) for i in rs.permutation(c)[:m]] if c else [];n[3]+=len(L_)
        for g,D_,e in((g0,LL[0],e0),(g1,LL[1],e1)):
            L=D_[r]
            if X is None: L.act(L_);g['down'](e,r,L,True)
            else: step(g,e,r,L,X,L_,True)
        cmp(r);st.audit()
    for r in range(N): new(r)
    for q in range(rounds):
        r=int(rs.randint(N))
        if len(LL[1][r].b)==NB:
            st.reset(r);n[5]+=1;[t[z][r].zero_() for t in g0['J'].ov.values() for z in(0,1)];assert int(st.by[r])==0;new(r);continue
        ev(r,{ro:[T.data(gn,128,dev) for _ in ATT] for ro in 'KV'});n[4]+=1
    J0,J1=g0['J'],g1['J'];pq=max(float(((J0.pq[k]-J1.pq[k]).abs()/J0.pq[k].abs()).max()) for k in J0.pq);assert set(J0.pq)==set(J1.pq)
    # pieces of another size
    os.environ['PKV164_CHUNK']='7';s2=setup(g1,1,6,dev,CAP(1,6));out=[]
    for c in('7','64'):
        os.environ['PKV164_CHUNK']=c;s2=setup(g1,1,6,dev,CAP(1,6));gm=torch.Generator(device=dev).manual_seed(9);L=U0();g1['J'].led={0:L};L.grow(5);[g1['hput'](0,i,ro,0,T.data(gm,640,dev),4,False) for ro in 'KV' for i in ATT];L.act([(i,2) for i in range(0,64,3)]);g1['down'](s2,0,L,False);out.append(torch.stack([g1['oget'](i,0,ro,0,5) for i in ATT for ro in 'KV']))
    pc=int((out[0]!=out[1]).sum())
    print(f'[codec {dev}] {n[4]} steps with a new block, {n[3]} units sent down, {n[5]} rows reset; {n[0]} comparisons of a unit with joint164.py\'s BF16 arena (at widths {dict(sorted(wd.items()))}): 4 and 3 bit differ in {n[1]}, signed in {n[2]} (largest relative error {big:.1e}); sums of the lowerings {pq:.1e} apart; pieces of 7 against 64: {pc} values differ; checks inside the drivers {len(J0.bad)} / {len(J1.bad)} bad {J1.bad[:2]}')
    for k,(c,x,o) in sorted(J1.ck.items()): print('   ',k,':',c,'times, bit for bit',o,f'largest {x:.1e}')
    ok=not bad and not J0.bad and not J1.bad and n[5]>0 and len(wd)==3 and (n[2]==0 and pq<1e-6 and pc==0 if dev=='cpu' else big<4e-3 and pq<1e-3);print(f'[codec {dev}]','PASS' if ok else 'FAIL');return ok,g0,g1
def alloc():
    import pkv164 as K;rs=np.random.RandomState(3);N,NB=8,24;st=K.Store([0,1],N,NB,(6000,2000,500),'cpu');full=0;sg=lambda I:torch.ones(len(I[0]),1,256);K.K3.G.update(Q=__import__('engine93hq'))
    U=[(l,h) for l in(0,1) for h in range(4)]
    def low(r,role,V,w):      # pages only: what lower() does to the tables
        n=int(st.n[V[0][0],r,V[0][1],K.RO[role]]);o=K.RO[role];a,h=np.array(V).T;A=(np.repeat(a,n),np.repeat(h,n),np.tile(np.arange(n),len(V)))
        if w==2 and o==0: st.h[A[0],r,A[1],A[2],5]=st._take(2,len(V)*n)
        st._give(0,st.h[A[0],r,A[1],A[2],6*o+w]);st.h[A[0],r,A[1],A[2],6*o+w]=0;st.w[a,r,h,o]=w;st._count(r);st._sync(r,0,n)
    for q in range(6000):
        r=int(rs.randint(N));x=rs.rand();n=int(st.n[0,r,0,0])
        if x<.03: st.reset(r)
        elif x<.6 and n<NB:
            keep=(st.h.copy(),st.n.copy(),list(st.nf))
            try:
                for role in 'KV':
                    for u in U: w=int(st.w[u[0],r,u[1],K.RO[role]]) or 4;st.ensure(r,role,[u],n,1,w)
                st._sync(r,n,n+1)
            except K.Full: full+=1;st._sync(r,n,n+1);st.reset(r)
        elif n:
            u=U[rs.randint(8)];role='KV'[rs.randint(2)];w=int(st.w[u[0],r,u[1],K.RO[role]])
            if w>2:
                try: low(r,role,[u],w-1)
                except K.Full: full+=1
        if q%50==0: st.audit()
    st.audit()
    for t in range(20):
        for r in rs.permutation(N):
            for a in st.values(): a[0][int(r)]=0;a[1][int(r)]=0
        assert st.nf==list(st.cap);left=st.cap[0];k=0
        for r in range(N):
            for u in U:
                for role in 'KV':
                    for b in range(NB):
                        w=int(st.w[u[0],r,u[1],K.RO[role]]) or int(rs.choice([3,4]))
                        if left>=w and k<st.cap[1]: st.ensure(r,role,[u],b,1,w);left-=w;k+=1
        assert st.nf[0]==left and (left<4 or k==st.cap[1] or (st.n==NB).all());[st._sync(r,0,NB) for r in range(N)];st.audit()
    print(f'[alloc] 6000 random steps with resets: pages whole, bytes = sum of blocks; refused {full} times when full; 20 refills used what was free PASS');return full>0
def ledger():
    import pkv164 as K,joint164 as J4,joint158 as J8;ok=True;g=ns(True);HB,Rw=g['HB'],g['Row'];import mk164;W=T.K_WIN;TAB=J4.both(J8.tabrow(Rw,mk164.C1,mk164.C2,W,HB),J4.unitrow(Rw,mk164.C1,mk164.C2,W))
    for sp in('s164p','f164_00','f164_05','f164_10'):
        if not os.path.exists(SD+sp+'.json'): print('[ledger]',sp,'not there');continue
        nd=[];o=[];no=0;rows=json.load(open(SD+sp+'.json'))['rows']
        for x in rows:
            p=len(x['prompt_ids']);e=p+x['n_end'];m=x['meta'];mk=lambda:TAB(K.tgt(p),m['M'],p,m['tab']) if m['j']=='Tab' else Rw(m['j'],K.tgt(p),m['M'],p)
            try: q=K.needs(mk(),p,e)
            except AssertionError as a: assert 'pkv163' in str(a),a;no+=1;continue
            L=mk();by=lambda:len(L.b)*sum(J4.KVB('KV'[i//32],w) for i,w in enumerate(K.uw(L)));top=by()
            if p in getattr(L,'tab',{}): L.act(p);top=max(top,by())
            for n in range(128*(p//128+1),e+1,128):
                if K.tgt(n)>len(L.b): L.add(1,n);top=max(top,by());assert by()==int(K.pages(L)@np.array([K.CP,K.SP,K.XP]))
            b=int(q@np.array([K.CP,K.SP,K.XP]));nd.append(q);o.append((m.get('arm',m['j']),top,b));ok&=top<=b
        if not nd: print(f'[ledger] {sp}: no unit rows, {no} rows lower single blocks');continue
        c=K.capacity(nd,len(nd));print(f'[ledger] {sp}: {len(nd)} unit rows ({no} of {len(rows)} lower single blocks: not for this store), pages {c} = {(c[0]*K.CP+c[1]*K.SP+c[2]*K.XP)/2**20:.1f} MiB, sum of the rows\' most bytes in the ledger {sum(x[1] for x in o)/2**20:.1f} MiB; pages over ledger, worst row {max(x[2]/x[1] for x in o if x[1]):.4f}; first rows',o[:3])
    print('[ledger]','PASS' if ok else 'FAIL');return ok
# ---------------------------------------------------------------- the kernel on the host
def shim():
    import attn164 as M;P=[*zip(M._C,M._T)];run=T.RUN;i=run.index('struct Arg');j=run.index('extern "C"');A='struct Arg { '+' '.join((f'const {c}* {x};' if k<10 else f'float* {x};') for k,(c,x) in enumerate(P))+' float sc, i3, i4; int nst, nkv, nb; }; static Arg A; static int RN;\n';c=', '.join('A.'+x for _,x in P)+', A.sc, A.i3, A.i4, A.nst, A.nkv, A.nb'
    body='static void body() { int me = cur; threadIdx.x = me; if (RN) pku_split<true>('+c+'); else pku_split<false>('+c+'); fin[me] = 1; swapcontext(&ctx[me], &mainc); }\n';s=T.SH+M.BODY+A+body+run[j:];d='/tmp/shim164_'+hashlib.md5(s.encode()).hexdigest()[:10];so=d+'.so'
    if not os.path.exists(so): open(d+'.cpp','w').write(s);subprocess.run(['g++','-O2','-std=c++17','-ffp-contract=off','-mfma','-mf16c','-w','-shared','-fPIC','-o',so+f'.{os.getpid()}',d+'.cpp'],check=True);os.replace(so+f'.{os.getpid()}',so)
    lib=ctypes.CDLL(so);n=len(P);F=ctypes.c_float;I=ctypes.c_int
    class Arg(ctypes.Structure): _fields_=[(f'p{k}',ctypes.c_void_p) for k in range(n)]+[('sc',F),('i3',F),('i4',F),('nst',I),('nkv',I),('nb',I)]
    def f(*a): assert all(x.is_contiguous() for x in a[:n]);z=Arg(*[x.data_ptr() for x in a[:n]],*a[n:n+6]);rc=lib.run163(ctypes.byref(z),a[0].shape[0],a[n+6],a[n+7]);assert rc==0,('threads left waiting',rc)
    M.SHIM[0]=f
def exact(g,i,role,r,n):
    """cpu163.exact for this store: fp64 values of blocks 0 .. n - 1, signed code not rounded to BF16"""
    import pkv164 as K;st=g['J'].ov;l=st.li[i];o=g['oget'](i,r,role,0,n).double();H_=K.K3.G['EF'].HP.hadamard(256,o.device).double().sign()/16
    for h in range(4):
        if n and st.w[l,r,h,K.RO[role]]==2:
            I=(np.full(n,l),np.full(n,h),np.arange(n));p=st.t(st.ent(r,role,I));k=4 if role=='K' else 8;R=256 if role=='K' else 128;c=st.C[p[:,:2]].reshape(n,2,R,k).permute(0,2,1,3).reshape(n,R,2*k);f=st.S[p[:,4]].view(torch.float16).double();sc=st.X[p[:,5]].view(torch.float16).double() if role=='K' else f[:,256:]
            y=(K.vals2(c).double()*f[:,:R,None]+f[:,R:2*R,None])*sc[:,None];y=y.transpose(1,2) if role=='K' else y;o[h]=(((y@H_)*st.sign(r,role,I).double())@H_).reshape(-1,256)
    return o
def filled(g0,g1,NB,dev,S,seed=7):
    """rows S = [(blocks, widths of the 64 units)], reached 4 > 3 > 2 from exact values by the drivers' functions; windows full of data"""
    N=len(S);n=[b for b,_ in S];cap=(sum(b*sum(u) for b,u in S)+sum(b*64 for b in n)*2,sum(n)*64,sum(n)*32);e0,e1=setup(g0,N,NB,dev),setup(g1,N,NB,dev,(sum(n)*256,)+cap[1:]);gn=torch.Generator(device=dev).manual_seed(seed);lens=[]
    for r,(b,u) in enumerate(S):
        if b:
            X={(i,ro):T.data(gn,128*b,dev) for i in ATT for ro in 'KV'}
            for g,e in((g0,e0),(g1,e1)): L=g['J'].led[r]=U0();L.grow(b);[g['hput'](r,i,ro,0,X[i,ro],4,False) for ro in 'KV' for i in ATT];L.act([(i,w) for i,w in enumerate(u) if w<4]);g['down'](e,r,L,False)
        for g in(g0,g1): g['J'].a2[r]=128*b
        lens.append(128*b+128+(37*r+11)%128)
    Ly={i:types.SimpleNamespace(li=i,nkv=4,D=256,Tcap=1024,wk=torch.stack([T.data(gn,256,dev) for _ in range(N)]),wv=torch.stack([T.data(gn,256,dev) for _ in range(N)]),ak=torch.zeros(N,4*256*1024*3//8+4*256*8*4,dtype=torch.uint8,device=dev),av=torch.zeros(N,4*256*1024*3//8+4*256*8*4,dtype=torch.uint8,device=dev)) for i in ATT}
    return Ly,torch.tensor([128*b for b in n],device=dev),torch.tensor(lens,device=dev),gn
def rows_(big):
    rs=np.random.RandomState(2);m=lambda c:[int(x) for x in rs.choice(c,64)];return [(0,[4]*64),(1,[4]*64),(2,[3]*64),(1,[2]*64),(3,m([4,3,2])),(big,m([4,3,2])),(big//2,m([4,3])),(4,[2]*32+[4]*32),(4,[3]*32+[2]*32)]
def compare(g0,g1,S,D,dev,tag,layers,rnd='1'):
    os.environ['PKV164_ROUND']=rnd;old=T.exact;T.exact=exact;Ly,d,l,gn=D;gn=torch.Generator(device=dev).manual_seed(11)
    try: o=T.compare(g0,g1,Ly,d,l,gn,dev,layers=layers)
    finally: T.exact=old;os.environ['PKV164_ROUND']='1'
    sch=[sorted(set(u)) if b else [] for b,u in S];return o,(T.verdict(o,sch,tag) if rnd=='1' else (T.verdict(o,sch,tag),all(x[2]<2*x[4]+4e-3 and x[3]<8e-3 for x in o))[1])
def cpuk(*G):
    for g in G: g['KN'].update(split=g['st_split'],ring=g['st_ring'],merge=g['st_merge'])
def kernel():
    shim();g0,g1=ns(False),ns(True);cpuk(g0,g1);S=rows_(20);D=filled(g0,g1,24,'cpu',S);ok=True
    for rnd in '10': o,v=compare(g0,g1,S,D,'cpu',f'kernel round {rnd}',(3,19),rnd);ok&=v;print(f'[kernel round {rnd}]','PASS' if v else 'FAIL')
    return ok
def build():
    import attn164 as M,sysconfig;from torch.utils.cpp_extension import include_paths;t=time.time();m=M.mod();assert hasattr(m,'pku_split_launch');print(f'[build] load_inline for {os.environ["TORCH_CUDA_ARCH_LIST"]}: {time.time()-t:.0f} s');f='/tmp/res164.cu';open(f,'w').write(M.HEAD+M.BODY+M.LAUNCH)
    r=subprocess.run(['nvcc','-c','-O3','-std=c++17','-arch=sm_89','-Xptxas','-v','-o','/tmp/res164.o',f,'-I'+sysconfig.get_paths()['include']]+['-I'+p for p in include_paths()],capture_output=True,text=True);z=[x.strip() for x in(r.stderr+r.stdout).splitlines() if 'registers' in x or 'error' in x or 'stack' in x];print('\n'.join(z[-8:]));return r.returncode==0
def spec():
    for a in('c164','s164'):
        S=json.load(open(SD+a+'.json'));R=[]
        for x in S['rows']:
            T_=x['meta'].get('tab') or [];
            if not any('k' in e or 'new' in e for _,e in T_): R.append(x);continue
            if a=='s164': continue
            t=[n for n,_ in T_ if n>len(x['prompt_ids'])];al=[[ro,l,h] for ro in 'KV' for l in range(8) for h in range(4)];y=json.loads(json.dumps(x));y['meta']['tab']=[[t[0],{'l':[u+[3] for u in al]}],[t[1],{'s':dict(map(lambda v:(v[0],v[1]),T_))[t[1]].get('s',[]),'l':[u+[2] for u in al[::2]]}],[t[3],{'l':[u+[2] for u in al[1::2]]}]];R.append(y)
        S['rows']=R;json.dump(S,open(SD+a+'p.json','w'));print('[spec]',a+'p',len(R),'rows',[x['meta'].get('arm',x['meta']['j']) for x in R])
    return True
def family():
    """joint164.py and the driver made from it take the store"""
    import importlib,pkv164 as K
    for n in('joint164','joint164m'):
        t=K.adapt(importlib.import_module(n).text()[0]);compile(t,n,'exec');assert t.count('    BN.main()\n    finish(out)\n')==1 and open(os.path.join(HERE,n+'.py')).read().count('_t,__file__=text();')==1,n;print('[family]',n,'takes the store')
    return True
def gdry():
    import gpu164p as M;shim();T.shim();torch.cuda.synchronize=lambda *a:None;return M.main('cpu')
if __name__=='__main__':
    ok=True
    for a in sys.argv[1:]: t=time.time();v=dict(spec=spec,codec=lambda:codec()[0],alloc=alloc,ledger=ledger,kernel=kernel,build=build,gdry=gdry,family=family)[a]();ok&=bool(v);print(f'== {a} {"PASS" if v else "FAIL"} {time.time()-t:.0f} s',flush=True)
    print('cpu164p','PASS' if ok else 'FAIL');sys.exit(not ok)
