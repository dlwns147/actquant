"""test365.py (step 365; CPU, no card, under a minute): cut365.py against the old conversion on random stores, and the driver's text with hook365.py.
usage: python test365.py   (torch CPU; statequant for statecodecs.py: env STATEQUANT = its src folder)
REAL code on both sides, read from its files: state179.py with state159b.py (convert, own_mat, encode, alloc, stores: the OLD path), ls126._plan / _write, pre126._plan, packed98.pack_codes / unpack_codes, gdn126.Lay, sw194.mat, statecodecs.fit_codes, d170.py,
dithlib170.py (E-0180, E-0159/code/w3: the engine env's), cut346.py (decode, encode, place), cut365.py
STAND-IN: the CUDA fit. Old and new both launch ref163.fit_parts on the card (engine env E168_REFFIT=1: fitref168); here both use the CPU fit of statecodecs.fit_codes, so this test says nothing about the two CUDA kernels (the GPU parity test does); state158 = the names state159b takes from it
Held equal after every event, bytes: codes, scales, queues, modes of all 5 stores, heads' places, arr, err, cs, st, W.sw, n0, the returned errors of every group, the pended matrix of every cut row"""
import os,sys,ast,copy,types,numpy as np,torch
sys.dont_write_bytecode=True;os.environ['E170_DM']='1';os.environ.setdefault('E346_ITEMS','64')
C=os.path.dirname(os.path.abspath(__file__));X_=os.path.normpath(os.path.join(C,'..','..'));D_=lambda *a:os.path.join(X_,*a)
sys.path[:0]=[C,D_('E-0180','code'),D_('E-0067','code'),os.environ.get('STATEQUANT','/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0054/StateQuant/src')]
torch.manual_seed(365);torch.set_num_threads(4)
def mod(name,**k):
    m=types.ModuleType(name);m.__dict__.update(k);sys.modules[name]=m;return m
def take(path,names,env):
    """the named functions / classes of a file, as written there, into env"""
    src=open(path).read();t=ast.parse(src);q=[n for n in t.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names];assert len(q)==len(names),(path,names)
    exec(compile(ast.Module(body=q,type_ignores=[]),path,'exec'),env);return env
import statecodecs,d170,dithlib170 as D
BASE=statecodecs.fit_codes
statecodecs.fit_codes=lambda x,bits,w,group=32,u=None:d170.fit_dither(x,bits,w,d170.CUR['layer'],d170.CUR['t'],d170.CUR['seed'],BASE,group,u)
p98=mod('packed98');p98.__dict__.update({k:v for k,v in take(D_('E-0159','code','w3','packed98.py'),('pack_codes','unpack_codes'),dict(torch=torch)).items() if k!='__builtins__'})
pr=take(D_('E-0126','code','pre126.py'),('_plan',),dict(torch=torch,_PL={}));PR=mod('pre126',_plan=pr['_plan'])
ls=take(D_('E-0126','code','ls126.py'),('_plan','_write'),dict(torch=torch));LS=mod('ls126',_plan=ls['_plan'],_write=ls['_write'])
Lay=take(D_('E-0159','code','w3','gdn126.py'),('Lay',),dict(torch=torch))['Lay']
matf=take(os.path.join(C,'sw194.py'),('mat',),dict(torch=torch,PR=PR,P=p98,D=D,d170=d170,K=128,V=128))['mat']
def fit_parts(x,bits,w,group=32):
    dec,z,rf,c,_=BASE(x,bits,w,group);return dec,rf,c[:,:,0],z
mod('ref163',fit_parts=fit_parts);mod('pkv179k')
QN=('qp','qps','qv','qvs');u8=torch.uint8;H,KD,NL,MF=32,128,3,5
raw=lambda t:t.contiguous().view(u8)
idx=take(os.path.join(C,'state158.py'),('idx',),dict(torch=torch))['idx']
BN=types.SimpleNamespace(S=types.SimpleNamespace(writes={}));V2=types.SimpleNamespace(U=types.SimpleNamespace(pend={},first=[0,0]))
class W: L={};d={};cs={};st={};sw={};cnt=None
mod('state158',V2=V2,K=None,R=types.SimpleNamespace(ls126=LS),SW=types.SimpleNamespace(mat=matf),W=W,C=None,BN=BN,BR=None,d170=d170,QN=QN,raw=raw,cost=None,idx=idx)
import state179 as S,cut365 as K,cut346 as C6
# ---------------------------------------------------------------- stores
W_W=torch.rand(NL,H,KD)*2+.05
def plan(b): return {l:(torch.tensor([b]*H if np.isscalar(b) else b,dtype=torch.int32),W_W[l]) for l in range(NL)}
def lay(p): return {l:Lay(p[l][0],p[l][1],'cpu') for l in range(NL)}
def stub(p,L): return types.SimpleNamespace(base=types.SimpleNamespace(plan=p,_pd={},group=32),dev=torch.device('cpu'),lay=L)
def store(L):
    d={}
    for l in range(NL):
        q=L[l];s=torch.exp(torch.randn(MF,q.NA)*.7)*.3
        d[l]=dict(codes=torch.randint(0,256,(MF,q.NB),dtype=u8),aux=s.half(),qp=torch.randint(0,256,(MF,8,H,KD),dtype=u8),qps=torch.rand(MF,8,H),qv=torch.randint(0,256,(MF,8,H,KD),dtype=u8),qvs=torch.rand(MF,8,H),mode=torch.full((MF,),-1,dtype=torch.int32))
    return d
WID=[6,4,3,2]
def world():
    """-> the state of one program: 8-bit store (st), A2 (W), middle stores 6, 4, 3, 2 bit"""
    pr["_PL"].clear()
    W.L=lay(plan([4,3]*16));W.d=store(W.L);W.sw={};S.clear()
    P8=plan(8);L8=lay(P8);st=store(L8)
    for l in range(NL): st[l]['mode'][:]=2
    for w in WID:
        p=plan(w);L=lay(p);m=types.SimpleNamespace(L=L,d=store(L),cs={l:torch.rand(MF,H,2) for l in range(NL)},st={l:torch.rand(MF,H,2) for l in range(NL)},stub=stub(p,L),wid=w)
        x=np.zeros((NL,H));m.F={l:S.lossmap(L[l],x[l],'cpu') for l in range(NL)};S.X.M.append(m);S.X.wid.append(w);S.X.use.append(np.ones((NL,H),bool));S.X.xl.append(x.astype(np.float32));S.X.names.append(f'V{w}')
    eng=types.SimpleNamespace(state_store=types.SimpleNamespace(lay=L8,dev=torch.device('cpu'),base=None));S.X.eng=eng;S.alloc(eng.state_store,MF);S.X.n0=0
    BN.S.writes={r:100+r for r in range(MF)};V2.U.pend={}
    return dict(st=st,eng=eng,X={k:getattr(S.X,k) for k in('at','g','dA','arr','err','n0','M','wid','use','names','xl','eng','crc')},W=dict(L=W.L,d=W.d,sw={}),pend={})
def use(w):
    for k,v in w['X'].items(): setattr(S.X,k,v)
    for k,v in w['W'].items(): setattr(W,k,v)
    V2.U.pend=w['pend']
def keep(w): w['X']['n0']=S.X.n0
def stores_of(w): return [w['st'],w['W']['d'],*(m.d for m in w['X']['M'])]
def same(a,b,what):
    n=0
    for k,(x,y) in enumerate(zip(stores_of(a),stores_of(b))):
        for l in x:
            for q in x[l]: assert torch.equal(raw(x[l][q]),raw(y[l][q])),(what,'store',k,'layer',l,q,int((raw(x[l][q])!=raw(y[l][q])).sum()));n+=x[l][q].numel()
    for l in range(NL):
        assert torch.equal(a['X']['at'][l],b['X']['at'][l]),(what,'at',l)
        for i,(m,o) in enumerate(zip(a['X']['M'],b['X']['M'])): assert torch.equal(m.cs[l],o.cs[l]) and torch.equal(m.st[l],o.st[l]),(what,'cs / st',i,l)
    assert np.array_equal(a['X']['arr'],b['X']['arr']),(what,'arr')
    x,y=a['X']['err'],b['X']['err'];assert x.tobytes()==y.tobytes(),(what,'err',np.argwhere((x!=y)&np.isfinite(x))[:4].tolist(),np.nanmax(np.abs(x-y)))
    assert a['X']['n0']==b['X']['n0'] and a['W']['sw']==b['W']['sw'],(what,'n0 / sw')
    assert sorted(a['pend'])==sorted(b['pend']),(what,'rows pended',sorted(a['pend']),sorted(b['pend']))
    for r in a['pend']: assert torch.equal(a['pend'][r],b['pend'][r]),(what,'pend',r,int((a['pend'][r]!=b['pend'][r]).sum()))
    return n
# ---------------------------------------------------------------- events
def groups(rng,where):
    """legal moves of one row: where [NL*H] = present store of every head; -> [(heads, width)] as the table gives them"""
    g={w:[] for w in WID}
    for x in rng.permutation(NL*H)[:int(rng.integers(1,NL*H*2//3))].tolist():
        now=8 if where[x]==0 else WID[where[x]-2];low=[w for w in WID if w<now]
        if low: w=low[int(rng.integers(len(low)))];g[w].append(x)
    return [(v,w) for w,v in g.items() if v]
def run(events=14,every=1,seed=1):
    K.EVERY=every;K.reset();a=world();b=copy.deepcopy(a);rng=np.random.default_rng(seed);nbytes=0;ng=nm=nh=0;bad=[];calls=[]
    g=dict(S158=S,V2=V2,J=types.SimpleNamespace(bad=bad),tally=lambda n,e,ok=None:calls.append((n,bool(ok))))
    for ev_no in range(events):
        d170.TT=torch.tensor(rng.integers(1,4000,MF),dtype=torch.int32);lens=rng.integers(200,4000,MF)
        items=[dict(_gen=[0]*int(rng.integers(1,500)),x=dict(rid=f'row{r}')) for r in range(MF)]
        rows=sorted(rng.permutation(MF)[:int(rng.integers(1,MF+1))].tolist()) if ev_no else list(range(MF));todo=[]
        for r in rows:
            where=np.concatenate([a['X']['at'][l][r].numpy() for l in range(NL)]).astype(int);c=groups(rng,where)
            if c: todo.append((r,c))
        if not todo: continue
        ev={r:(0,0,0,0,[],c) for r,c in todo};old={}
        def sl_of(w): return types.SimpleNamespace(state=dict(S=w['st']),lens=lens,items=items)
        use(a);a['pend'].clear()
        for r,c in todo: old[r]=[S.convert(a['eng'],sl_of(a),r,x,int(lens[r]),False,g['tally'],bad) for x in c]
        keep(a)
        use(b);b['pend'].clear();sl=sl_of(b);assert K.ahead(g,b['eng'],sl,ev,False) is ev
        for r,c in todo:
            for x,e in zip(c,old[r]):
                q=K.convert(S,b['eng'],sl,r,x,int(lens[r]),False,g['tally'],bad);assert q.dtype==e.dtype and q.tobytes()==e.tobytes(),('returned errors',ev_no,r,x[1],q[:4],e[:4])
            assert K.fresh(r) and not K.fresh(r)
        keep(b);assert not K.B.ready and not bad,bad;nbytes+=same(a,b,f'event {ev_no}');ng+=sum(len(c) for _,c in todo);nh+=sum(len(q) for _,c in todo for q,_ in c);nm+=len(todo)>1
    bits={w:int((a['X']['arr'][2+i]>=0).sum()) for i,w in enumerate(WID)};assert all(ok for _,ok in calls)
    print(f'[test365] {events} events (check every {every}), {nm} with several rows, {ng} row-groups, {nh} head moves, heads that arrived at {bits}: old = new, {nbytes} bytes of stores compared; checks of cut365 that ran {len(calls)-0}, all true');assert min(bits.values())>0 and K.B.st['old_way']==0
    return a,b,g
def negative():
    """the test sees a fault: one queue byte and one scale of the new path's result changed"""
    a,b,g=run(3,1,7);s=stores_of(b)
    for name,f in(('a queue byte',lambda:s[2][1]['qp'].view(-1)[17].bitwise_xor_(1)),('a scale',lambda:s[3][0]['aux'].view(torch.int16).view(-1)[5].bitwise_xor_(1))):
        f()
        try: same(a,b,'negative')
        except AssertionError: f();continue
        raise SystemExit('test365 FAIL: a changed '+name+' is not seen')
    print('[test365] a changed queue byte and a changed scale are both seen')
def text():
    """the driver's text as k365.sh builds it: hook346 (clock) around hook365 around pkv179k.adapt"""
    import pkv179k as stubbed;del sys.modules['pkv179k']
    import pkv179k,hook346,hook365
    for k in [k for k in sys.modules if k.startswith(('win179','joint'))]: del sys.modules[k]
    base=pkv179k.adapt;argv=sys.argv;sys.argv=['x','--base','refill187.py','--driver','joint187','--spec','s','--out','o'];g=dict(__name__='gen',__file__=os.path.join(C,'refill179k.py'));saved=dict(os.environ)
    try:
        exec(compile(open(g['__file__']).read(),g['__file__'],'exec'),g);pkv179k.adapt=hook346.adapted(hook365.adapted(base));t,_=g['text']('joint187')
    finally: pkv179k.adapt=base;sys.argv=argv;os.environ.clear();os.environ.update(saved)
    compile(t,'joint187','exec')
    for w in("cut365').ahead(","cut365').convert(","cut365').fresh(","hook365').on(globals())","hook346').on(globals(),eng)"): assert t.count(w)==1,(w,t.count(w))
    old=ast.parse(t);print(f'[test365] driver text of joint187 with both hooks: compiles, {len(t.splitlines())} lines, the 4 places and the clock are in')
if __name__=='__main__':
    run(9,1,1);run(6,4,2);negative();text();print('test365 PASS')
