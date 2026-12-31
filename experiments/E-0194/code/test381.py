"""test381.py (step 381): tests of cut381.py. The random stores are test365.py's (imported), PYTHONPATH must hold cut381/ (the switch itself is tested too)
 cpu     (no card, about 80 s) old = the oldest code (state159b.convert) and cut365.cut, new = cut381.cut; dithered and plain (d371) codec; all width pairs, 1 to 5 rows, rows taken anew in between; stores, places, modes, counters, books, errors, pended matrices, bytes.
         The CUDA fit has a stand-in. Then faults that must be seen: a head written to a wrong place, a wrong queue, a place that is not the ledger's
 count   torch calls and waits of one event of q179r50Op0's mean size (24 layers, 117 heads, 5 row-groups), old and new
 gpu     (card, about 1 min) as cpu with the real kernel, 24 layers, 24 rows; waits inside an event counted (set_sync_debug_mode); ms an event, old and new, full check and none
  cuts A B   ms a state cut event of two runs, their [cut381] line
 same A B   output files of two runs of one spec, cmp; log lines of cuts and checks but for the NUMBER of checks and encodes"""
import os,sys,json,re,time,subprocess,types
os.environ.setdefault('STATEQUANT','/SSD/actquant_rloop/E-0054/StateQuant/src')
A_='/SSD/actquant_rloop/';L=A_+'E-0191/logs/';O=A_+'E-0194/b/';C=os.path.dirname(os.path.abspath(__file__))
def load():
    global np,torch,F,K,N,T
    import numpy as np,torch,test365 as F;K=F.K;N=sys.modules.get('cut381');assert N and N.DONE==['cut365'] and K.cut is N.cut,'the switch is not at work: PYTHONPATH=.../cut381'
    import cut381 as T;assert T is N;K.report=lambda:None
def move(x,dev,seen):
    """everything a world holds, to the card, in place"""
    if torch.is_tensor(x): return x.to(dev)
    if id(x) in seen: return x
    if isinstance(x,tuple): return tuple(move(v,dev,seen) for v in x)      # not in seen: a tuple's id is free again once it is replaced
    seen.add(id(x))
    if isinstance(x,dict):
        for k in x: x[k]=move(x[k],dev,seen)
    elif isinstance(x,list): x[:]=[move(v,dev,seen) for v in x]
    elif isinstance(x,(types.SimpleNamespace,)) or type(x).__name__=='Lay':
        for k,v in vars(x).items(): setattr(x,k,move(v,dev,seen))
    elif isinstance(x,torch.device): return torch.device(dev)
    return x
def anew(w,r):
    """a new text in slot r, as refill162b.py sets it"""
    for l in range(F.NL): w['X']['at'][l][r]=0;w['st'][l]['mode'][r]=2;[m.d[l]['mode'].__setitem__(r,-1) for m in w['X']['M']]
    w['X']['arr'][:,r]=-1;w['X']['arr'][0,r]=0;w['X']['err'][:,r]=np.nan
def small(rng,where,heads):
    x=[v for v in rng.permutation(F.NL*32)[:heads].tolist() if where[v]!=5];g={}
    for v in x: now=8 if where[v]==0 else F.WID[where[v]-2];low=[q for q in F.WID if q<now];g.setdefault(low[int(rng.integers(len(low)))],[]).append(v)
    return list((v,q) for q,v in g.items())
def drive(old,events,seed,dev='cpu',heads=None,rows=None,look=None,hook=None,redo=.3,compare=True):
    """old: 'first' (state159b.convert) | 'c365'; look None: as in a run"""
    K.reset();T.T.of=None;a=F.world();import copy;b=copy.deepcopy(a);rng=np.random.default_rng(seed);bad=[];calls=[];pairs={};nb=nh=nm=0;tm=dict(old=[],new=[]);lens=np.zeros(F.MF,int)+150
    if dev!='cpu': a,b=(move(w,dev,set()) for w in(a,b))
    g=dict(S158=F.S,V2=F.V2,J=types.SimpleNamespace(bad=bad),tally=lambda n,e,ok=None:calls.append((n,bool(ok))));sync=lambda:dev=='cpu' or torch.cuda.synchronize()
    for e in range(events):
        if e and rng.random()<redo: r=int(rng.integers(F.MF));anew(a,r);anew(b,r);lens[r]=150
        F.d170.TT=torch.tensor(rng.integers(1,4000,F.MF),dtype=torch.int32,device=dev);lens+=rng.integers(1,60,F.MF);items=[dict(_gen=[0]*int(rng.integers(1,500)),x=dict(rid=f'row{r}')) for r in range(F.MF)]
        rs=sorted(rng.permutation(F.MF)[:rows or int(rng.integers(1,F.MF+1))].tolist());todo=[]
        for r in rs:
            where=np.concatenate([a['X']['at'][l][r].cpu().numpy() for l in range(F.NL)]).astype(int);c=small(rng,where,heads) if heads else F.groups(rng,where)
            for q,w in c:
                for x in q: k=(8 if where[x]==0 else F.WID[where[x]-2],w);pairs[k]=pairs.get(k,0)+1
            if c: todo.append((r,c))
        if not todo: continue
        sl=lambda w:types.SimpleNamespace(state=dict(S=w['st']),lens=lens,items=items);n0=K.B.n
        F.use(a);a['pend'].clear();sync();t=time.perf_counter()
        if old=='first': ra={r:[F.S.convert(a['eng'],sl(a),r,x,int(lens[r]),False,g['tally'],bad) for x in c] for r,c in todo}
        else: ra={r:[v[3] for v in q] for r,q in K._cut365(g,a['eng'],sl(a),todo,bool(look)).items()}
        sync();tm['old'].append(time.perf_counter()-t);F.keep(a);K.B.n=n0;K.B.pend.clear()
        F.use(b);b['pend'].clear();hook and hook(e,b);sync();t=time.perf_counter();ev={r:(0,0,0,0,[],c) for r,c in todo}
        assert K.ahead(g,b['eng'],sl(b),ev,bool(look)) is ev;sync();tm['new'].append(time.perf_counter()-t)
        if not compare: K.B.ready={};F.keep(b);return bad
        for r,c in todo:
            for x,q in zip(c,ra[r]): z=K.convert(F.S,b['eng'],sl(b),r,x,int(lens[r]),False,g['tally'],bad);assert z.dtype==q.dtype and z.tobytes()==q.tobytes(),('returned errors',e,r,x[1],z[:4],q[:4])
            assert K.fresh(r) and not K.fresh(r)
        F.keep(b);assert not K.B.ready and not bad,bad;nb+=F.same(a,b,f'event {e}');nh+=sum(len(q) for _,c in todo for q,_ in c);nm+=len(todo)>1
    assert all(ok for _,ok in calls);print(f'[test381] old = {old}: {events} events, {nm} with several rows, {nh} heads, moves {dict(sorted(pairs.items(),reverse=True))}: old = new, {nb} bytes; looks {K.B.st["checked"]}',flush=True);return pairs,tm
def plain(on):
    import d371
    if on: d371.torch2();d371.cuts()
    else: K.C6.encode=d371.KEEP.pop('encode');F.D.dither_quad,F.d170.fit_dither=d371.KEEP.pop('quad'),d371.KEEP.pop('fit')
def faults():
    def wrong(name,sub,what):
        f=getattr(T,name);setattr(T,name,sub(f))
        try: bad=drive('first',1,5,rows=2,compare=False)
        finally: setattr(T,name,f)
        assert bad and bad[0][0]==what,(name,bad);print(f'[test381] fault in {name}: seen, {bad[0][0]}')
    n=[0]
    def last(f):      # one head's codes of the target written over another head's place
        def g(k,l,r,h,b):
            h=np.array(h)
            if np.ndim(k)==0: h[-1]=(h[-1]+1)%32      # a target: one store, one layer
            return f(k,l,r,h,b)
        return g
    def lost(f):
        def g(*a): c,x=f(*a);x=x.clone();x[-1,-1]*=1.01;return c,x
        return g
    wrong('c_at',last,'bytes of other heads moved');wrong('encode',lost,'conversion is not the old one')
    q=T.Read.queue
    def swap(s,P,u,n): return q(s,P,u,n).flip(0)
    T.Read.queue=swap
    try: bad=drive('first',1,5,rows=2,compare=False)
    finally: T.Read.queue=q
    assert bad and bad[0][0]=='bytes of other heads moved',bad;print('[test381] fault in the queue: seen')
    def hook(e,b): b['X']['at'][1][:,3]=4
    try: drive('first',1,5,hook=hook,compare=False)
    except AssertionError as x: assert 'ledger' in str(x),x;print('[test381] a head not where the ledger has it: seen')
    else: raise SystemExit('test381 FAIL: wrong place not seen')
def fits():
    """the real ref163.fit_parts against cut381's form of it, with a stand-in for the kernel alone: same arguments, same parts"""
    import importlib.util as iu;s=iu.spec_from_file_location('ref163_real',os.path.join(C,'..','..','E-0163','code','ref163.py'));R=iu.module_from_spec(s);s.loader.exec_module(R);seen=[]
    class Ker:
        def __getitem__(k,sz):
            def f(x,rf,cc,zz,bits,w,*q,**kw): seen.append((sz,q,kw,bits.tolist(),w.sum().item()));rf.copy_(x.abs()+.1);cc.copy_(x.abs().amax(-2)+w.mean());zz.copy_((x*2).round())
            return f
    R._parts_kernel=Ker();keep=K.C6.RF_,T.T.fit;K.C6.RF_=R;T.T.fit=None;n0=N.N['fits_asked']
    try:
        for b in(2,3,4,6):
            for n in(32,96): x,w=torch.randn(n,128,128),torch.rand(n,128);u=R.fit_parts(x[None],torch.full((n,),b,dtype=torch.int32),w,32)[1:];v=T.fit(K.C6,x,b,w,32);assert len(v)==3 and all(torch.equal(p,q) for p,q in zip(u,v)) and seen[-1]==seen[-2] and seen[-1][2]['HAS_TWO'] is (b==2),(b,n)
    finally: K.C6.RF_,T.T.fit=keep
    assert N.N['fits_asked']==n0;print('[test381] fit_parts of ref163.py without its question to the card: same launch, same parts')
def cpu():
    load();t=time.time();fits();T.FIRST,T.EVERY=2,3;P={}
    for old,n,s in(('first',7,1),('c365',9,2)): p,_=drive(old,n,s);P.update(p)
    plain(True);import d371;c=d371.N['cuts'];p,_=drive('first',7,3);P.update(p);assert d371.N['cuts']>c;plain(False)
    assert len(P)==10,('width pairs not all there',sorted(P));faults();print(f'test381 cpu PASS ({time.time()-t:.0f} s)')
def count():
    """what python launches and waits for, one event"""
    load();from torch.utils._python_dispatch import TorchDispatchMode;F.NL,F.MF=24,3;F.W_W=torch.rand(24,32,128)*2+.05;n={};off=[0]
    VIEW=('view','reshape','slice','select.int','expand','unsqueeze','squeeze','alias','detach','as_strided','unbind','split','transpose','permute','t.default')
    class M(TorchDispatchMode):
        def __torch_dispatch__(s,f,ty,a=(),k=None):
            if not off[0]: q=str(f).replace('aten.','');v='view' if q.startswith(VIEW) and not q.startswith('select_') else 'wait' if '_local_scalar' in q else 'call';n[v]=n.get(v,0)+1
            return f(*a,**(k or {}))
    def tick(o,name,k,inner=True):
        f=getattr(o,name)
        def g(*a,**q):
            if not off[0]: n[k]=n.get(k,0)+1
            off[0]+=not inner
            try: return f(*a,**q)
            finally: off[0]-=not inner
        setattr(o,name,g)
    R=K.C6.RF_;tick(R,'fit_parts','fit kernel',False);tick(F.statecodecs if hasattr(F,'statecodecs') else sys.modules['statecodecs'],'fit_codes','fit kernel',False)
    K.L_=K.C6.L_;tick(K,'L_','upload that waits');K.C6.L_=K.L_;tick(torch.Tensor,'cpu','wait');tick(torch.Tensor,'tolist','wait');go=T.Up.go
    def up(s,d):
        if not off[0]: n['upload, no wait']=n.get('upload, no wait',0)+1
        return go(s,d)
    T.Up.go=up;old,new=K._cut365,T.cut;res={}
    def shot(f,name):
        def g(*a):
            n.clear()
            with M(): o=f(*a)
            res[name]=dict(n);return o
        return g
    K._cut365=shot(old,'old');K.cut=shot(new,'new')
    for look in(True,False):
        T.FIRST=0;T.EVERY=10**9;E0=K.EVERY;K.EVERY=10**9;K.reset();r0=K.reset
        def reset(): r0();K.B.n=3
        K.reset=reset;drive('c365',1,11,heads=117,rows=1,look=look);K.reset=r0;print('[count]','with the full check' if look else 'no full check   ',json.dumps(res))
def gpu():
    os.environ['E346_ITEMS']='1024';load();import warnings,importlib.util as iu;X=os.path.normpath(os.path.join(C,'..','..'));t0=time.time()
    def real(name,p): m=iu.module_from_spec(s:=iu.spec_from_file_location(name,p));sys.modules[name]=m;s.loader.exec_module(m);return m
    R=real('ref163',X+'/E-0163/code/ref163.py');K.C6.RF_=R;sys.path.insert(0,X+'/E-0168/code');import fitref168;F.BASE=fitref168.fit_codes_ref;F.NL,F.MF=24,12;F.W_W=torch.rand(24,32,128)*2+.05
    nw=T.cut;hidden=[]
    def quiet(*a):      # events without a check: every wait before the one at the end is written down
        if T.FIRST: return nw(*a)
        c=torch.Tensor.cpu
        def cpu_(x): torch.cuda.set_sync_debug_mode('default');return c(x)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always');torch.Tensor.cpu=cpu_;torch.cuda.set_sync_debug_mode('warn')
            try: return nw(*a)
            finally: torch.Tensor.cpu=c;torch.cuda.set_sync_debug_mode('default');hidden.extend(str(x.message)[:120] for x in w if 'synchroniz' in str(x.message))
    K.cut=quiet
    for pl in(False,True):
        if pl: plain(True)
        T.FIRST,T.EVERY=2,3;drive('first',3,1+pl,'cuda',rows=2);out={}
        for look in(True,False):      # 12 events of the run's mean size; the first ones hold kernel loads
            T.FIRST,T.EVERY=(10**9,1) if look else (0,10**9);keep=K.EVERY,K.reset;r0=K.reset
            def reset(): r0();K.B.n=3
            K.EVERY=1 if look else 10**9;K.reset=reset;_,tm=drive('c365',16,21,'cuda',heads=88,rows=None if look is None else 1,redo=.6);K.EVERY,K.reset=keep;out[look]={k:float(np.median(v[4:]))*1e3 for k,v in tm.items()}
        print(f"[gpu] {'plain' if pl else 'dithered'} codec, ms an event (median of 12, 88 heads, 24 layers, {F.MF} slots): no check old {out[False]['old']:.1f} new {out[False]['new']:.1f}; full check old {out[True]['old']:.1f} new {out[True]['new']:.1f}",flush=True)
    assert N.N['fits_asked']==0,'the fit still asks the card for the width';print(f'[gpu] waits inside {N.N["events"]} events beside the one at the end: {len(hidden)} {sorted(set(hidden))[:3]}');print(f'test381 gpu PASS ({time.time()-t0:.0f} s)')
def same(a,b):
    import glob,numpy as np;bad=[];G=[{f[len(O+n):] for f in glob.glob(O+n+'.jsonl*')} for n in(a,b)];G[0]==G[1] and '.jsonl' in G[0] or bad.append(('files',sorted(G[0]^G[1])));t=[]
    for x in sorted(G[0]&G[1]):
        if x.endswith(('.info.json','.p163.json')): continue      # times and memory
        r=subprocess.run(['cmp',O+a+x,O+b+x],capture_output=True,text=True);t.append(x)
        if r.returncode:
            bad.append(x);print('[cmp]',r.stdout.strip() or r.stderr.strip())
            if x.endswith('.npz'): p,q=(np.load(O+n+x,allow_pickle=True) for n in(a,b));print('[cmp]   arrays that differ',[k for k in sorted({*p.files,*q.files}) if k not in p.files or k not in q.files or p[k].tobytes()!=q[k].tobytes()])
    S=((r'events checked in full \d+','events checked in full #'),(r'at cuts together \d+','at cuts together #'),(r'(\[j107\] check (?:c365|state heads left alone).*?): \d+ times',r'\1: # times'));y=[]
    for n in(a,b):
        s=[l for l in open(L+n+'_pk.log',errors='replace') if re.match(r'\[(s159|j149|d371|j107|two139u|br190)\]|\[c365\] cuts',l)]
        for u,v in S: s=[re.sub(u,v,l) for l in s]
        y.append(sorted(s))
    d=[(u,v) for u,v in zip(*y) if u!=v];(d or len(y[0])!=len(y[1])) and bad.append(('log lines',len(y[0]),len(y[1]),d[:1]))
    e=[re.findall(r"^\[cut381\] end: changed \['cut365'\]; events (\d+)",open(L+n+'_pk.log',errors='replace').read(),re.M) for n in(a,b)];(not e[0] and e[1] and int(e[1][-1])>0) or bad.append(('layer at work in',e))
    J=[json.loads(l) for l in open(O+a+'.jsonl')] if '.jsonl' in G[0] else [];m=[json.load(open(O+n+'.jsonl.p163.json')).get('peak') if os.path.exists(O+n+'.jsonl.p163.json') else None for n in(a,b)]
    print(f"[cmp] {a} {b}: {len(J)} rows, {sum(len(g['gen']) for g in J)} tokens, {len(t)} files {t}, {len(y[0])} log lines: {'the same' if not bad else 'NOT the same '+str(bad)[:1500]}; peak memory {m}",flush=True);print(f'cmp381 {a} {b}','same' if not bad else 'DIFFERENT');return not bad
def cuts(a,b):
    v=[]
    for n in(a,b): s=open(L+n+'_pk.log',errors='replace').read();t=json.loads(re.findall(r'^\[t346\] (.*)$',s,re.M)[-1]);e=int(re.findall(r'^\[c365\] cuts: events (\d+)',s,re.M)[-1]);v.append(t['state_cuts_s']/e*1e3);print(f"[cuts] {n}: {t['state_cuts_s']} s in state cuts, {e} events, {v[-1]:.1f} ms an event")
    print('[cuts]',re.findall(r'^\[cut381\] end: .*$',s,re.M)[-1]);print(f"STATE CUTS {v[0]:.1f} -> {v[1]:.1f} ms an event, x {v[0]/v[1]:.2f}; target 40 ms {'met' if v[1]<=40 else 'NOT met'}");return True
if __name__=='__main__':
    m=sys.argv[1]
    if m=='same': sys.exit(not same(*sys.argv[2:4]))
    if m=='cuts': sys.exit(not cuts(*sys.argv[2:4]))
    dict(cpu=cpu,count=count,gpu=gpu)[m]()
