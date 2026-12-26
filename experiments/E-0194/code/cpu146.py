"""cpu146.py: CPU test of peak146.py on the smoke spec P146_SPEC. Stubs: model, prefill, kernels of the layer step, br185's loop. Real: packers, store, order of events, ledger, conversion of the one state store with plans, codes and scales of both, reads, finish.
(1) every width and every chain an arm uses: the packed tensor decodes to the accuracy driver's value bit for bit, a layer at a time and all layers together; sizes against the ledger's; (2) the run; (3) the converted store = one encode of the matrix decoded from the 8-bit codes, bytes"""
import os,sys,json,types,tempfile,numpy as np,torch
def packers(Mo):
    H,D,BF,Z=Mo.H,Mo.D,Mo.BF,Mo.Z;g=torch.Generator().manual_seed(146);Z.grp='t';n=0;Z.att=np.arange(8)
    for rep in range(3):
        x=((torch.randn(8,H,128,D,generator=g)*torch.randn(8,H,1,D,generator=g).mul(.7).exp()*torch.randn(8,H,128,1,generator=g).mul(.3).exp()+1.5*torch.randn(8,H,1,D,generator=g))).to(BF)
        for j,ch in(('SPs',(2,)),('HKs',(4,)),('HKs',(4,3)),('HKs',(4,3,2)),('HKs',(3,)),('HKs',(3,2)),('PMK',(16,)),('PMK',(16,8)),('PMK',(16,8,4)),('PMK',(16,8,4,2)),('PMK',(8,4)),('PMK',(8,)),('PMK',(4,2)),('PMK',(2,))):
            for b in(0,5):
                for u in(1,8):
                    Mo.UNIT=u;Z.kv.clear();Z.first.clear();xs={ro:x for ro in 'KV'};y=Mo.want(b,xs,j,[list(ch)]*8 if j=='PMK' else list(ch),True);f=lambda ro,c:x[c]
                    Mo.put(b,f,[ch[0]]*8 if j=='PMK' else ch[0],j,chain=[list(ch[1:])]*8 if j=='PMK' else ch[1:]);Mo.same(b,y,f'{j} {ch}');n+=1;z=sum(v.b.numel() for v in Z.kv.values());w=ch[-1];assert z==(8*Mo.PQB[w] if j=='PMK' else Mo.HB(j,w)),(j,ch,z)
                    if j=='HKs' and len(ch)>1:      # the same through the lowerings one after another
                        Z.kv.clear();Mo.put(b,f,ch[0],j);[Mo.lower(b,w) for w in ch[1:]];Mo.same(b,y,f'{j} {ch} one event at a time')
                    if j=='PMK' and len(ch)>1 and b==0:
                        Z.kv.clear();Z.first.clear();Mo.put(b,f,[ch[0]]*8,j,chain=[[]]*8);[Mo.halve(q,w,1) for w in ch[1:] for q in range(8)];Mo.same(b,y,f'{j} {ch} one event at a time')
    for j,w in(('SPs',2),('HKs',3)):      # one wrong bit must be seen
        Z.kv.clear();y=Mo.want(5,xs,j,[w],True);Mo.put(5,f,w,j);k0=Z.tl.copy();b0=list(Z.bad);Z.kv[3,'K',5].b[1000]^=1;Z.tl.clear();Mo.same(5,y,'planted');assert Z.tl=={'planted, K: packed tensor decodes to the accuracy run\'s value, bit for bit':[8,7],'planted, V: packed tensor decodes to the accuracy run\'s value, bit for bit':[8,8]},Z.tl;Z.tl.clear();Z.tl.update(k0);Z.bad[:]=b0
    print('[cpu] one flipped bit in one tensor is seen')
    for k,(c,o) in Z.tl.items(): print(f'[cpu] {k}: {o} of {c}')
    m=[(k,c-o) for k,(c,o) in Z.tl.items() if c!=o];print('[cpu] packers:',n,'cases;','PASS' if not m else f'DIFFER {m}; first {Z.bad[:3]}',flush=True);Z.tl.clear();Z.bad.clear();Z.kv.clear();Z.first.clear();Mo.UNIT=1;return not m
def run(Mo):
    import gdn126 as G,packed98 as P,statecodecs as SC,cpu139u as U
    U.fits();Z,SW,C,BN,BR,d170=Mo.Z,Mo.SW,Mo.C,Mo.BN,Mo.BR,Mo.d170;cp=torch.device('cpu');u8=torch.uint8;z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t);x=Mo.SPEC['rows'][0];Lp=len(x['prompt_ids']);tmp=tempfile.mkdtemp()
    pl={q:(torch.as_tensor(np.asarray(b)),torch.as_tensor(np.asarray(w)).float()) for q,(b,w) in torch.load(os.environ['E168_PLAN'],map_location='cpu',weights_only=False)['plan'].items()};lay={q:G.Lay(*pl[q],cp) for q in range(24)};g=torch.Generator().manual_seed(1)
    st={q:dict(codes=z(1,L.NB,t=u8),aux=z(1,L.NA,t=torch.float16),qp=torch.randint(0,100,(1,8,32,128),generator=g).to(u8),qps=torch.rand(1,8,32),qv=torch.randint(0,100,(1,8,32,128),generator=g).to(u8),qvs=torch.rand(1,8,32),f32=z(1,32,128,128),mode=torch.ones(1,dtype=torch.int32)) for q,L in lay.items()}
    X={q:(torch.randn(32,128,6,generator=g)@torch.randn(32,6,128,generator=g))*.3+.2*torch.randn(32,128,128,generator=g) for q in range(24)};base=types.SimpleNamespace(plan=pl,_pd={},group=32);ss=types.SimpleNamespace(lay=lay,dev=cp,base=base,eng_rec=list(range(24)),prefill_pw={0:1},pre_codes={},_ex={0:1},last=1,pw=types.SimpleNamespace(layers={0:1}))
    att=list(range(3,32,4));rec=[i for i in range(32) if i not in att];end=Lp+x['n_end'];Tc=P.up(end,1024);e0=types.SimpleNamespace(probe={i:dict(kind='static',bk=3,bv=3) for i in att},nkv=4,hd=256,dev=cp,capture=None);bf=lambda v:v.to(torch.bfloat16);noise=bf(torch.randn(4,1999,256,generator=g)*torch.randn(4,1,256,generator=g).mul(.7).exp()+torch.randn(4,1,256,generator=g));col=lambda r,n:noise[:,(n*7+13*r)%1999]
    d170.TT=z(1,t=torch.int32);d170.SB=z(1,t=torch.int32);C.CS.clear();cnt=[0,0];o0=[None]
    class Eng:
        _target=staticmethod(lambda n:128*Mo.tgt(n))
        def step(s,sl,toks,m=None):
            C.BUF.setdefault('Y',z(1,32,128,128));S=sl.state['S']
            if o0[0]: C.BUF['Y'][0]=SW.mat(Z.LB[23],S[23],0,23,int(d170.TT[0])-1);o0[0]=None
            for q in range(24):
                assert int(S[q]['mode'][0])==2
                if q not in C.CS: C.CS[q]=(torch.tensor(C.CO[q]),z(1,32,5))
                C.CS[q][1][...,0]+=1
            d170.TT.add_(1);n=int(sl.lens[0])
            for k,i in enumerate(att): lys[i].wk[0][:,n%256]=col(0,n+k);lys[i].wv[0][:,n%256]=col(5,n+k)
            if Z.meas or n%97==0:
                for k,i in enumerate(att[::7]): y=Mo.attend(torch.randn(1,16,256,generator=g)*.1,lys[i],None,None,None,.25,1);cnt[Z.meas]+=1;assert y.isfinite().all()
            sl.lens[0]+=1;Mo.EF.EngineF._pack_rows(s,sl);return torch.zeros(1,50)
    eng=Eng();sl=types.SimpleNamespace(state={'S':st},items=[None],lens=torch.zeros(1,dtype=torch.long),done={},rows=[{i:[P.stages_of(dict(kind='static',bk=3,bv=3),Tc)[0],[],0] for i in att}],views={},cache=types.SimpleNamespace(layers={}))
    def pf(ids):
        e=-(-len(ids)//128);d170.TT[0]=e
        for q in range(24): d170.CUR.update(layer=q,t=e-1);Mo.ls126._write(ss,{'S':{q:dict(codes=st[q]['codes'],aux=st[q]['aux'],f32=X[q][None])}},[torch.tensor([0])])
    vars(eng).update(state_store=ss,dev=cp,prefill=pf,att=att,rec=rec,nkv=4,hd=256,graph_info=dict(failed=None,replays=0),_slices=[sl]);BN.EI.build=lambda *a,**k:(eng,None);torch.cuda.synchronize=lambda *a:None;lys=sl.cache.layers;cv=Mo.convert;done=[0]
    def convert(sl_):
        t=int(d170.TT[0])-1;want={}
        for q in(0,11,23): d=dict(codes=z(1,Z.LB[q].NB,t=u8),aux=z(1,Z.LB[q].NA,t=torch.float16),f32=SW.mat(lay[q],st[q],0,q,t)[None].clone());k=dict(d170.CUR);d170.CUR.update(layer=q,t=t);Mo.ls126._write(types.SimpleNamespace(lay=Z.LB,dev=cp,base=types.SimpleNamespace(plan=Z.pB,_pd={},group=32)),{'S':{q:d}},[torch.tensor([0])]);d170.CUR.update(k);want[q]=d
        cv(sl_);o0[0]=1;done[0]+=1
        for q,d in want.items(): assert all(torch.equal(d[n].reshape(-1).view(u8),st[q][n].reshape(-1).view(u8)) for n in('codes','aux')) and d['codes'].any(),('converted bytes',q)
        assert V2n(ss.lay)==Mo.PB
    V2n=Mo.V2.nbytes;Mo.convert=convert
    def loop():
        e,_=BN.EI.build()
        for i in att: lys[i]=P.ArenaLayer(e0,i,Tc);assert lys[i].ak.numel()==8
        for i in rec: lys[i]=types.SimpleNamespace(conv_states={0:z(1,8192,3,t=torch.bfloat16)})
        e.prefill(list(x['prompt_ids']));t=e._target(Lp);f=lambda o,k,a,b:torch.stack([col(o,n+k) for n in range(a,b)],1)
        for k,i in enumerate(att):
            if t: lys[i].put_all(0,'K',3,Tc,f(0,k,0,t));lys[i].put_all(0,'V',3,Tc,f(5,k,0,t))
            p=torch.arange(t,Lp)%256;lys[i].wk[0][:,p]=f(0,k,t,Lp);lys[i].wv[0][:,p]=f(5,k,t,Lp)
        sl.lens[0]=Lp;sl.done[0]=t;it=dict(x=x,_gen=[0]);sl.items[0]=it;BR.apply185(e,sl,[(0,['rsr'])],None,None)
        while len(it['_gen'])<x['n_end']: e.step(sl,None,1);it['_gen'].append(0)
    BR.main=loop;out=tmp+'/o';sys.argv+=['--out',out,'--spec',Mo.R.SD+Mo.CPS+'.json','--no-graph'];Mo.main();import mk146;q=json.load(open(out+'.p146.json'));kd=os.environ.get('P146_KEEP');kd and json.dump(q,open(f'{kd}/{Mo.CPS}.jsonl.p146.json','w'));k=mk146.check(q,Mo.SPEC);assert done[0]==(q['sx'] is not None) and cnt[0] and cnt[1]
    e=[v for v in q['events'] if v['kind']=='stored'];print('[cpu] run',Mo.CPS,': conversions',done[0],'at',q['sx'],'; reads dense / block by block',cnt,'; events',{k:sum(v['kind']==k for v in q['events']) for k in dict.fromkeys(v['kind'] for v in q['events'])},'; checked',k);w=max(e,key=lambda v:sum(v['req'].values()));print('[cpu] most stored, requested',w['req'],'sum',sum(w['req'].values()),'allocated by the 512 B rule',sum(w['alloc'].values()),'ledger',w['ledger']);print('[cpu] stored by name against formula',q['final']);print('[cpu]',Mo.CPS,'ALL PASS',flush=True)
def go(Mo):
    torch.set_grad_enabled(False);ok=packers(Mo) if os.environ.get('P146_PACK','1')=='1' else True;run(Mo);assert ok
