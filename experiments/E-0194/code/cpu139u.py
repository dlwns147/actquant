"""cpu139u.py: CPU tests of joint139u.py (old) and joint139us.py (signed) on their smoke specs. Model, prefill, kernels of the layer step and br185's loop are stubs; real: Row, ledger, install, KV arena(s) and 3 -> 2 bit, both state stores, prompt codes and join of both plans (d170 / statecodecs fit, state98f.join), sw194.to_b on all 24 layers, modes, retire, checks and finish.
(1) ledger of Row = mk139u.simU at every token for every prompt length of the three arms; (2) the run; (3) prompt codes of an LzO row in the second store = the end plan's own, byte for byte; (4) after a conversion the second store = one encode of the matrix decoded from the 8-bit CODES (the FP32 slab is spoiled before), queue bytes the same"""
import os,sys,json,types,tempfile,numpy as np,torch
import mk139u as MK,replay104 as R,two139u as V2,packed98 as P,state98f as SF,statecodecs as SC
W,SW,C,BN,BR,d170=V2.W,V2.SW,V2.C,V2.BN,V2.BR,V2.d170;cp=torch.device('cpu');QN=('qp','qps','qv','qvs')
def ledger(Mo,arms,signed):
    n=ran=0
    for a in arms:
        pl,cm,pb,b2,src=MK.EP[a];k0=(Mo.PB,Mo.LS) if signed else (Mo.PB,)
        if signed: Mo.PB=Mo.LS=pb
        else: Mo.PB=pb
        assert Mo.XB==MK.UB and Mo.B2==b2;X=[x for k in range(7 if a=='FH' else 8) for x in MK.rd(f'bd39{a}_{k:02d}')['rows']]
        for p in sorted({len(x['prompt_ids']) for x in X}):
            for j in('LzU','LzO'):
                L=Mo.Row(j,Mo.tgt(p),MK.M);F=MK.simU(j,p,p+MK.CAP,MK.M,pb,b2);ran+=1
                for t in range(p+1,p+MK.CAP+1):
                    k=Mo.tgt(t)-len(L.b)
                    if k: L.add(k,t)
                    assert (L.x,L.a,L.now())==F[t] and L.now()<=MK.M,(a,j,p,t,L.x,L.a,L.now(),F[t]);n+=1
        print(f'[cpu] {a} {pl}: ledger of the driver = the closed formula at every token, all {len(X)} rows ({len({len(x["prompt_ids"]) for x in X})} prompt lengths), LzU and LzO, never over {MK.M}',flush=True)
        if signed: Mo.PB,Mo.LS=k0
        else: Mo.PB=k0[0]
    print('[cpu] cases',ran,'tokens',n,flush=True)
def fits():
    import trishim190 as TR,fitref168;f0=TR.fake
    def fake():
        m=f0();tl=m['triton.language'];t=TR.T;tl.exp2=TR.f1(torch.exp2);tl.sqrt_rn=TR.f1(torch.sqrt);tl.broadcast_to=lambda x,s:t(x.t.expand(s),x.d);tl.extra.cuda=types.SimpleNamespace(libdevice=tl.extra.libdevice);m['triton'].next_power_of_2=lambda n:1<<(n-1).bit_length();return m
    TR.fake=fake;fitref168._RF=TR.load_mods(('statequant.kernels._stepquant_triton','ref163')).ref163
def run(Mo,rows,extra=None,signed=False):
    import gdn126 as G
    N=len(rows);tmp=tempfile.mkdtemp();u8=torch.uint8;z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t);form=lambda f:{q:(torch.as_tensor(np.asarray(b)),torch.as_tensor(np.asarray(w)).float()) for q,(b,w) in torch.load(f,map_location='cpu',weights_only=False)['plan'].items()}
    pl=form(os.environ['E168_PLAN']);lay={q:G.Lay(*pl[q],cp) for q in range(24)};st={q:dict(codes=z(N,L.NB,t=u8),aux=z(N,L.NA,t=torch.float16),qp=z(N,8,32,128,t=u8),qps=z(N,8,32),qv=z(N,8,32,128,t=u8),qvs=z(N,8,32),f32=z(N,32,128,128),mode=torch.ones(N,dtype=torch.int32)) for q,L in lay.items()}
    gen=torch.Generator().manual_seed(1);X={q:(torch.randn(32,128,6,generator=gen)@torch.randn(32,6,128,generator=gen))*.3+.2*torch.randn(32,128,128,generator=gen) for q in range(24)}
    base=types.SimpleNamespace(plan=pl,_pd={},group=32);ss=types.SimpleNamespace(lay=lay,dev=cp,base=base,fast_kind='S2_GGA_PW',eng_rec=list(range(24)),li_of=list(range(24)),check=False,prefill_pw={q:dict(O=X[q][None]) for q in range(24)},pre_codes={})
    jn=SF.FastStore.join
    while jn.__closure__ and any(callable(q.cell_contents) for q in jn.__closure__): jn=next(q.cell_contents for q in jn.__closure__ if callable(q.cell_contents))
    ss.join=lambda sl,r,c1:jn(ss,sl,r,c1);d170.TT=d170.SB=z(N,t=torch.int32);C.CS.clear();torch.cuda.synchronize=lambda *a:None;g=torch.Generator().manual_seed(0);end=max(len(x['prompt_ids'])+x['n_end'] for x in rows)+1;Tc=P.up(end,1024);att=list(range(3,32,4));bf=lambda x:x.to(torch.bfloat16)
    e0=types.SimpleNamespace(probe={i:dict(kind='static',bk=3,bv=3) for i in att},nkv=4,hd=256,dev=cp,capture=None);lys={i:P.ArenaLayer(e0,i,Tc) for i in att};sl=types.SimpleNamespace(state={'S':st},items=[None]*N,lens=torch.zeros(N,dtype=torch.long),done={},rows=[None]*N,cache=types.SimpleNamespace(layers=lys),meta_h=torch.tensor([3,3,Tc],dtype=torch.int32).expand(8,N,3),set_meta=lambda r:None)
    noise=bf(torch.randn(4,1999,256,generator=g)*torch.randn(4,1,256,generator=g).mul(.7).exp()+torch.randn(4,1,256,generator=g));col=lambda r,n:noise[:,(n*7+13*r)%1999];memo={};seen=[]
    def pf(ids):
        e=-(-len(ids)//128);d170.TC.clear();d170.TC.update({q:e for q in range(24)});two=base.plan is not pl;seen.append((two,BR.B.FP['on']))
        if (two,e) not in memo:
            memo[two,e]={}
            for q in range(24): d170.CUR.update(layer=q,t=e-1);b,w=base.plan[q];_,zz,rf,c,_=SC.fit_codes(X[q][None],b,w,32,None);memo[two,e][q]=(None,zz,rf,c,b)
        ss.pre_codes=memo[two,e]
    class Eng:
        def attend(s,*a,**k): raise AssertionError
        _target=staticmethod(lambda n:128*Mo.tgt(n))
        def step(s,sl_,toks,m=None):
            live=torch.tensor([x is not None for x in sl_.items]);C.BUF.setdefault('Y',z(N,32,128,128))
            for q in range(24): C.CS.setdefault(q,(None,z(N,32,5)))[1][st[q]['mode']>=2,:,0]+=1;W.cs[q][W.d[q]['mode']>=2,:,0]+=1;assert not ((st[q]['mode']>=2)&(W.d[q]['mode']>=2)).any() and bool((((st[q]['mode']>=2)|(W.d[q]['mode']>=2))[live]).all())
            W.cnt.add_((W.d[23]['mode']>=2).int())
            for r in list(chkpend): chkpend.remove(r);C.BUF['Y'][r]=SW.mat(W.L[23],W.d[23],r,23,int(d170.TT[r])-1)
            for q in range(24): st[q]['f32'].fill_(float('nan'))      # nothing may read an exact copy
            d170.TT.add_(1)
            for r in range(N):
                if sl_.items[r]:
                    n=int(sl_.lens[r]);sl_.lens[r]+=1
                    for k,i in enumerate(att): lys[i].wk[r][:,n%256]=col(r,n+k);lys[i].wv[r][:,n%256]=col(r+5,n+k)
            EF._pack_rows(s,sl_);return torch.zeros(N,50)
    chkpend=[];EF=sys.modules['engine98f'].EngineF;eng=Eng();S8=Mo.S8;vars(eng).update(state_store=ss,dev=cp,prefill=pf,att=att,nkv=4,hd=256,graph_info=dict(failed=None,replays=1),specs_of=lambda L:S8.specs_static(att,[3]*8,[3]*8));EF._pack_rows=lambda s,sl_:P.EngineArena._pack_rows(s,sl_);BN.EI.build=lambda *a,**k:(eng,None);W.converted=0;tb=SW.to_b
    def to_b(ss_,stA,r):
        t=int(d170.TT[r])-1;old={q:({n:stA[q][n][r].clone() for n in('codes','aux',*QN)},SW.mat(lay[q],stA[q],r,q,t)) for q in(0,11,23)};E=tb(ss_,stA,r);chkpend.append(r);W.converted+=1
        for q,(o,M) in old.items():
            L=W.L[q];d={n:torch.zeros_like(W.d[q][n][:1]) for n in('codes','aux')};d['f32']=M[None].clone();k=dict(d170.CUR);d170.CUR.update(layer=q,t=t);R.ls126._write(W.stub,{'S':{q:d}},[torch.tensor([0])]);d170.CUR.update(k)
            assert all(torch.equal(d[n][0].reshape(-1).view(u8),W.d[q][n][r].reshape(-1).view(u8)) for n in('codes','aux')) and all(torch.equal(W.d[q][n][r],o[n]) for n in QN) and all(torch.equal(stA[q][n][r],o[n]) for n in o)
        return E
    SW.to_b=to_b
    def loop():
        e,_=BN.EI.build();extra and extra(Mo,Tc,att)
        for r,x in enumerate(rows):
            L=len(x['prompt_ids']);e.prefill(list(x['prompt_ids']));c1=types.SimpleNamespace(layers=[types.SimpleNamespace(recurrent_states={0:X[q][None]}) for q in range(24)]);ss.join(sl,r,c1);t=e._target(L);d170.TT[r]=d170.TC[0];sl.lens[r]=L;sl.done[r]=t;sp=e.specs_of(L);sl.rows[r]={i:[P.stages_of(sp[i],Tc)[0],[],0] for i in att};sl.items[r]=dict(x=x,_gen=[0])
            for q in(0,11,23):      # the joined codes against the plan's own encode
                D,Ly=(st[q],lay[q]) if x['meta']['j']=='LzU' else (W.d[q],W.L[q]);s2=ss if x['meta']['j']=='LzU' else W.stub;d={n:torch.zeros_like(D[n][:1]) for n in('codes','aux')};d['f32']=X[q][None].clone();d170.CUR.update(layer=q,t=int(d170.TT[r])-1);R.ls126._write(s2,{'S':{q:d}},[torch.tensor([0])]);df={n:(int((d[n][0].reshape(-1).view(u8)!=D[n][r].reshape(-1).view(u8)).sum()),d[n][0].numel(),int(D[n][r].count_nonzero()),int(d[n][0].count_nonzero())) for n in('codes','aux')};assert not any(v[0] for v in df.values()),('joined codes',r,q,df);O=W.d[q] if D is st[q] else st[q];assert not O['codes'][r].any()
                for n in QN: D[n][r]=torch.randint(0,100,D[n][r].shape,generator=g).to(D[n].dtype)
            f=lambda o,k,a,b:torch.stack([col(r+o,n+k) for n in range(a,b)],1)
            for k,i in enumerate(att):
                if t: lys[i].put_all(r,'K',3,Tc,f(0,k,0,t));lys[i].put_all(r,'V',3,Tc,f(5,k,0,t))
                p=torch.arange(t,L)%256;lys[i].wk[r][:,p]=f(0,k,t,L);lys[i].wv[r][:,p]=f(5,k,t,L)
        while any(sl.items):
            td=[(r,a) for r,it in enumerate(sl.items) if it for t,a in it['x']['sched'] if t==len(it['_gen'])]
            if td: BR.apply185(e,sl,td,None,None)
            e.step(sl,None,N)
            for r,it in enumerate(sl.items):
                if it:
                    it['_gen'].append(0)
                    if len(it['_gen'])>=it['x']['n_end']: sl.items[r]=None;sl.lens[r]=0;sl.done.pop(r,None)
    out=tmp+'/o';BR.main=loop
    if '--out' not in sys.argv: sys.argv+=['--out',out]
    if '--spec' not in sys.argv: sys.argv+=['--spec',R.SD+Mo.CPS+'.json']
    sys.argv+=['--no-graph'];Mo.main();q={k:v for k,v in np.load(out+'.j107.npz').items()};print('[cpu] run:',MK.checkq(q,json.load(open(sys.argv[sys.argv.index('--spec')+1])) if '--spec' in sys.argv else Mo.SPEC));lz=[x['meta']['j']=='LzU' for x in rows];assert seen==[(not a,False) for a in lz] and W.converted==3,(seen,W.converted);print('[cpu] prompt codes of both plans = their own encode; conversions',W.converted,'from the 8-bit codes alone (exact slab NaN), queue kept; ALL PASS')
PART=os.environ.get('CPU139','ledger run')      # the two halves can go to two jobs
def old(Mo):
    torch.set_grad_enabled(False)
    if 'ledger' in PART: ledger(Mo,('FA','FC'),False)
    if 'run' in PART: fits();run(Mo,json.load(open(sys.argv[sys.argv.index('--spec')+1]))['rows'])
def signed(Mo):
    torch.set_grad_enabled(False)
    if 'ledger' in PART: ledger(Mo,('FH',),True)
    if 'run' not in PART: return
    fits();Mo.CHK=False;Mo.EI.attend_arena_i=lambda *a:None;run(Mo,Mo.SPEC['rows'],signed=True)
