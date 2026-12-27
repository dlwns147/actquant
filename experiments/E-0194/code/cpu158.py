"""cpu158.py (container, CPU): tests of step 158
  wid      wid158.json: widths of plan HX1017, 768 = layer * 32 + head (mk158.py is torch free)
  kern     the kernel SOURCES of kern158.py program by program (trishim190.py), one toy layer of 8 heads (8 bit in store 1; 2 2 3 4 6 8 3 2 in store 2), 4 rows, 8 steps, closed loop of state158.step158 with real conversions (state158.convert): row 1 lowers heads 1 2 5 before step 3 and head 0 6 before step 5; row 2 all
           at step 3; row 0 nothing; row 3 idle. Against the UNCHANGED sw194.step_sw / to_b: every head never lowered = the run without a conversion, every head lowered at step 3 = the whole-row conversion there, at 5 = the one there: read values, codes, scales, queue bit for bit; the other store's codes not written
  compile  the real Triton compiler on the four kernels with both plans' widths (sm_120, no GPU)
  dry S    joint158.py (S = s158) or joint157.py (s158o) read and run up to the first call of the engine: its own checks of spec and plans, its install, the records'
  joint158.py cpu158 -> go(): the whole driver on c158 = cpu139u.run as cpu157.go takes it (stubs: model, prefill, layer step, attention, br185's loop), gates per head in the stub, sw194.to_b on a copy of the row against every conversion, then mk158.py check on its output"""
import os,sys,json,types
def rows_of(n): return json.load(open('/SSD/actquant_rloop/E-0191/specs/'+n+'.json'))
def wid():
    import torch,numpy as np,hashlib;f='/SSD/actquant_rloop/E-0183/plans/HX1017.pt';p=torch.load(f,map_location='cpu',weights_only=False)['plan'];w=[int(b) for q in sorted(p) for b in np.asarray(p[q][0])];assert len(w)==768
    json.dump(dict(HX1017=w,sha256=hashlib.sha256(open(f,'rb').read()).hexdigest()),open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'wid158.json'),'w'));print('[wid]',{b:w.count(b) for b in sorted(set(w))})
def kern():
    sys.argv=sys.argv[:1];import numpy as np,torch,sw194 as S,trishim190 as TR,test190s1 as TS,fitref168,state158 as X8;from sw194 import C,BN,G,K,V,QN,W,d170,ls126
    torch.set_grad_enabled(False);cp=torch.device('cpu');f0=TR.fake;KEEP=[]
    def fake():      # = test194sw.py
        m=f0();tl=m['triton.language'];T=TR.T;tl.exp2=TR.f1(torch.exp2);tl.sqrt_rn=TR.f1(torch.sqrt);tl.broadcast_to=lambda x,s:T(x.t.expand(s),x.d);tl.extra.cuda=types.SimpleNamespace(libdevice=tl.extra.libdevice);m['triton'].next_power_of_2=lambda n:1<<(n-1).bit_length();return m
    TR.fake=fake;N0=('gdn98k','gdn98x','gdn126s','gdn190r','cmp191k');old=TR.load_mods(N0);new=TR.load_mods((*N0,'kern158'));fitref168._RF=TR.load_mods(('statequant.kernels._stepquant_triton','ref163')).ref163;k8=new.kern158;X8.K=k8
    new.gdn126s._sts=k8._sts;new.cmp191k._m0=k8._m0;new.cmp191k._comp=k8._comp;new.gdn190r._rsr=k8._rsr;k8.same()
    m,Hk,Hb=4,4,8;bA,bB=torch.tensor([8]*8),torch.tensor([2,2,3,4,6,8,3,2]);g=torch.Generator().manual_seed(0);wA,wB=torch.rand(Hb,K,generator=g)+.5,torch.rand(Hb,K,generator=g)+.5;cA,cB=((torch.rand(1,Hb,3,generator=g)*torch.tensor([.004,.5,.5])).numpy().astype(np.float32) for _ in 'ab');UT=TS.tables(None,1,Hb);per=old.gdn126s.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':',1)[0]))['auto_max']);d170.NLAY[0]=1;KEYS=('codes','aux')+QN;raw=lambda t:t.contiguous().reshape(-1).view(torch.uint8);S.LIM={};S.COPY=False
    def run(plan,mine,n=8):
        """plan {step: {row: heads | None}}"""
        md=new if mine else old;S.K9=C.K9=md.cmp191k;S.G9=BN.G9=md.gdn190r;z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t);lay={0:G.Lay(bA,wA,cp)};ss=types.SimpleNamespace(lay=lay,dev=cp,base=types.SimpleNamespace(plan={0:(bA,wA)},_pd={},group=32));src=TS.make_layer(bA.tolist(),m,cp,5)[1]
        d=dict({q:src[q].clone() for q in KEYS},f32=z(m,Hb,K,V),mode=torch.tensor([2,2,2,1],dtype=torch.int32));KEEP.extend([lay,d,ss]);C.CO=cA;C.CS.clear();C.BUF.clear();BN.S.ut=[UT[:,0].contiguous()];BN.S.st=z(1,m,Hb,3);BN.S.writes={r:0 for r in range(m)};ls126._C.clear();d170.TT=d170.SB=torch.arange(m,dtype=torch.int32)*7+37
        S.alloc(ss,m,{0:(bA,wA)},{0:(bB,wB)},cA,cB,(C.KAP,C.TAU),(C.KAP,C.TAU));KEEP.append(W.L);W.sw={};eng=types.SimpleNamespace(state_store=ss);sl=types.SimpleNamespace(state={'S':{0:d}},items=[dict(_gen=[],x=dict(rid=r)) for r in range(m)]);O=[];D=[];ck={};bad=[]
        if mine: X8.alloc(ss,m);X8.X.eng=eng
        def tally(k,e,ok): ck.setdefault(k,[]).append(ok)
        for s in range(n):
            for r,hs in plan.get(s,{}).items(): X8.convert(eng,sl,r,hs,100+s,True,tally,bad) if mine else S.to_b(ss,{0:d},r)
            inp=TS.inputs(m,Hb,Hk,cp,100+s);o=torch.zeros(m*Hb,V,dtype=torch.bfloat16);(X8.step158 if mine else S.step_sw)(md.gdn126s,None,0,*inp,o,lay[0],d,z(m,Hb,K,V),True,m,Hb,Hk,K,V,8,4,{},per);O.append(o.view(m,Hb,V).clone());D.append([{q:e[q].clone() for q in KEYS} for e in(d,W.d[0])])
            if mine and s in plan:
                for r in plan[s]: x=ck.setdefault('kernel decode = torch decode of whichever store',[]);x.append(torch.equal(C.BUF['Y'][r],X8.V2.U.pend.pop(r)))
        assert not bad and all(all(v) for v in ck.values()),(bad,ck);return O,D,C.CS[0][1].clone(),W.cs[0].clone(),{k:len(v) for k,v in ck.items()}
    P={3:{1:[1,2,5],2:None},5:{1:[0,6]}};A=run({},False);B=run({3:{1:None,2:None}},False);B5=run({5:{1:None}},False);M=run(P,True);Lb,La=W.L[0],G.Lay(bA,wA,cp);n=e=fz=0
    def head(D,s,st,L,r,h): _,c,a,nb,na=L.heads[h];x=D[s][st];return [raw(x['codes'][r,c:c+nb]),raw(x['aux'][r,a:a+na]),*(raw(x[q][r][:,h]) for q in QN)]
    for s in range(8):
        for r in range(m):
            for h in range(Hb):
                at=next((t for t in P if r in P[t] and (P[t][r] is None or h in P[t][r])),99);low=s>=at;R=(A if not low else B if at==3 else B5)
                if r==3: R=A
                n+=1;e+=not torch.equal(M[0][s][r,h],R[0][s][r,h]) or not all(torch.equal(x,y) for x,y in zip(head(M[1],s,int(low),Lb if low else La,r,h),head(R[1],s,int(low),Lb if low else La,r,h)))
                if low: x,y=(head(M[1],t,0,La,r,h)[:2] for t in(s,at-1));fz+=not all(torch.equal(u,v) for u,v in zip(x,y));fz+=not all(torch.equal(u,v) for u,v in zip(head(M[1],s,0,La,r,h)[2:],head(M[1],s,1,Lb,r,h)[2:]))
                else: fz+=bool(head(M[1],s,1,Lb,r,h)[0].any())
    ca,cb=M[2][...,0],M[3][...,0];want=torch.tensor([[8.]*8,[5,3,3,8,8,3,5,8],[3.]*8,[0.]*8]);live=torch.tensor([1.,1,1,0])[:,None];print(f'[kern] {n} head-steps (read values, codes, scales, queue) against the unchanged kernels and conversions: {e} differ; stores that must stand still or queues that part: {fz}; writes by the kernels = the plan {torch.equal(ca,want) and torch.equal(cb,(8-want)*live)}; checks inside',M[4],'heads of row 1 differ between the runs compared:',not torch.equal(A[0][7][1],B[0][7][1]))
    assert e==fz==0 and torch.equal(ca,want) and torch.equal(cb,(8-want)*live) and not torch.equal(A[0][7][1],B[0][7][1]);print('[kern] PASS')
def comp():
    sys.argv=sys.argv[:1];import time,torch,sw194 as S,test190s1 as TS,kern158 as K8;from triton.runtime.driver import driver;from triton.backends.compiler import GPUTarget;from sw194 import C,G,K,V
    driver.set_active(types.SimpleNamespace(get_current_device=lambda:120,get_current_stream=lambda d:0,get_current_target=lambda:GPUTarget('cuda',120,32),get_device_capability=lambda d=0:(12,0)));cp=torch.device('cpu');m,H,Hk=2,8,4;done=[];K8.install()
    class Rec:
        def __init__(s,f,n): s.f,s.n=f,n
        def __getitem__(s,g):
            def run(*a,**k): t=time.time();x=s.f.warmup(*a,grid=g,**k);assert 'cubin' in x.asm;done.append((s.n,k['BC']));print(f'[compile] {s.n} BC {k["BC"]} {time.time()-t:.1f} s',flush=True)
            return run
    import gdn126s as GS,cmp191k as K9,gdn190r as G9
    for M,n in((GS,'_sts'),(K9,'_m0'),(K9,'_comp'),(G9,'_rsr')): setattr(M,n,Rec(getattr(M,n),n))
    bits=[2,3,4,6,8,2,3,8];L,d=TS.make_layer(bits,m,cp,1);X=torch.zeros(m,H,K,V);g=torch.full((m,H),2,dtype=torch.int32);tt=torch.tensor([5,6],dtype=torch.int32);inp=TS.inputs(m,H,Hk,cp,1);o=torch.zeros(m*H,V,dtype=torch.bfloat16);per=GS.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':',1)[0]))['auto_max'])
    K9.m0(L,d,X,g,tt,3,1);GS.step(*inp,o,L,d,X,L.xcls,True,m,H,Hk,K,V,8,NW=4,nw={},per=per,mode=g.clamp(max=1),msel=1,chk=True,dm=1,tt=tt,sb=tt,ly=3);K9.comp(L,d,X,X.clone(),inp[1],inp[3],inp[4],torch.zeros(H,3),torch.zeros(m,H,5),g,tt,.5,.05,3,1,True,Hk);G9.step(L,d,X,g,tt,torch.zeros(2,H,K,9),torch.zeros(m,H,3),32.,3,1)
    assert sorted(done)==sorted((n,b) for n in('_sts','_m0','_comp','_rsr') for b in(2,3,4,6,8));print('[compile] PASS',len(done))
def dry(q):
    import tap157,torch;d=rows_of(q);os.environ.update(E93_MF=str(len(d['rows'])),E191_CMP=d['cmp']);sys.argv=['joint158.py','--spec',f'/SSD/actquant_rloop/E-0191/specs/{q}.json','--out','/tmp/dry'];mine=q!='s158o'
    import joint157,joint158;t,F=(joint158 if mine else joint157).text();g=dict(__name__='drv',__file__=F);exec(compile(t,q,'exec'),g);(joint158 if mine else tap157).wrap(g)
    class Done(Exception): pass
    def bm(): g['BN'].install();raise Done
    g['BN'].main=bm
    try: g['main']();raise SystemExit('the engine was never called')
    except Done: assert tap157.T.rows==d['rows'];print('[cpu dry]',q,len(d['rows']),'rows PASS',flush=True)
def go(Mo):
    """as cpu157.go"""
    import torch,numpy as np,mk158 as M8,tap157;torch.set_grad_enabled(False);S8=Mo.S158;s=open(os.path.join(Mo.D0,'cpu139u.py')).read();rows=Mo.SPEC['rows'];JT=repr(Mo.JT);n=[0,0]
    def rep(a,b,k=1):
        nonlocal s;assert s.count(a)==k,(s.count(a),a);s=s.replace(a,b)
    rep("x['meta']['j']=='LzU'","x['meta']['j'] in "+JT,3);rep("import mk139u as MK,","import mk157 as MK,");rep("print('[cpu] run:',MK.checkq(q,json.load(open(sys.argv[sys.argv.index('--spec')+1])) if '--spec' in sys.argv else Mo.SPEC));","");rep(" and W.converted==3","")
    rep("ss.pre_codes=memo[two,e]","ss.pre_codes=memo[two,e];return None,torch.randn(1,50,generator=torch.Generator().manual_seed(5))+.3*two*torch.arange(50)/50")
    rep("EF._pack_rows(s,sl_);return torch.zeros(N,50)","c3,c2=(torch.tensor([float(Mo.J.led[r].b.count(w)) for r in range(N)]) for w in(3,2));sig=.3*torch.stack([h.float().mean(1) for h in Mo.S158.X.hb]).mean(0)+.05*c3+.11*c2;EF._pack_rows(s,sl_);return torch.randn(1,50,generator=g)+sig[:,None]*torch.arange(50)/50")
    rep("C.CS.setdefault(q,(None,z(N,32,5)))[1][st[q]['mode']>=2,:,0]+=1;W.cs[q][W.d[q]['mode']>=2,:,0]+=1;assert not ((st[q]['mode']>=2)&(W.d[q]['mode']>=2)).any() and bool((((st[q]['mode']>=2)|(W.d[q]['mode']>=2))[live]).all())","ga,gb=Mo.S158.gates(q,st[q]);C.CS.setdefault(q,(None,z(N,32,5)))[1][...,0]+=ga>=2;W.cs[q][...,0]+=gb>=2;assert not ((ga>=2)&(gb>=2)).any() and bool(((ga>=2)|(gb>=2))[live].all())")
    rep("for r in list(chkpend): chkpend.remove(r);C.BUF['Y'][r]=SW.mat(W.L[23],W.d[23],r,23,int(d170.TT[r])-1)","for r in range(N):\n                if sl_.items[r]: C.BUF['Y'][r]=torch.where((gb[r]>=2)[:,None,None],SW.mat(W.L[23],W.d[23],r,23,int(d170.TT[r])-1),SW.mat(lay[23],st[23],r,23,int(d170.TT[r])-1))")
    for a,b in(('col(r,n+k)','col(0,n+k)'),('col(r+5,n+k)','col(5,n+k)'),('col(r+o,n+k)','col(o,n+k)'),("torch.randint(0,100,D[n][r].shape,generator=g)","torch.randint(0,100,D[n][r].shape,generator=torch.Generator().manual_seed(9))")): rep(a,b)
    b0=tap157.install
    def install(g,rows):
        b0(g,rows);bd=g['EI'].build
        def build(*a,**k): o=bd(*a,**k);tap157.T.ids%=50;return o
        g['EI'].build=build
    tap157.install=install;cv=S8.convert;SW,W,d170,QN=S8.SW,S8.W,S8.d170,S8.QN
    def convert(eng,sl,r,heads,nn,*a):      # against sw194.to_b itself, whole row, on a copy (memo: same stored bytes)
        st=sl.state['S'];ss=eng.state_store;one={q:{k:(v[r:r+1].clone() if k!='f32' else torch.zeros(1,*v.shape[1:])) for k,v in d.items()} for q,d in st.items()};keep=(W.d,W.cs,W.st,W.cnt,W.pend,d170.TT,W.A);z=lambda x:torch.zeros_like(x[:1])
        W.d={q:dict({k:z(v) for k,v in d.items() if k!='mode'},mode=torch.tensor([-1],dtype=torch.int32)) for q,d in keep[0].items()};W.cs={q:z(v) for q,v in keep[1].items()};W.st=[z(v) for v in keep[2]];W.cnt=z(keep[3]);W.pend={};d170.TT=keep[5][r:r+1].clone()
        for d in one.values(): d['mode'][0]=2
        try: SW.to_b(ss,one,0);full=W.d
        finally: W.d,W.cs,W.st,W.cnt,W.pend,d170.TT,W.A=keep
        e=cv(eng,sl,r,heads,nn,*a);hs=range(768) if heads is None else heads
        for x in hs:
            q,h=divmod(x,32);_,c,o,nb,na=W.L[q].heads[h];y,f=W.d[q],full[q];assert torch.equal(y['codes'][r,c:c+nb],f['codes'][0,c:c+nb]) and torch.equal(y['aux'][r,o:o+na],f['aux'][0,o:o+na]) and all(torch.equal(y[k][r][:,h],f[k][0][:,h]) for k in QN),('not sw194.to_b',r,q,h);n[1]+=1
        n[0]+=1;return e
    S8.convert=convert;ns=dict(__name__='cpu139u',__file__=os.path.join(Mo.D0,'cpu139u.py'));exec(compile(s,'cpu139u.py','exec'),ns);ns['fits']();Mo.CHK=os.environ.get('J115_CHK')=='1';Mo.EI.attend_arena_i=lambda *a:None;Mo.kcheck=lambda *a:None;ns['run'](Mo,rows,signed=True);o=sys.argv[sys.argv.index('--out')+1];print(f'[cpu] {n[0]} conversions, {n[1]} heads: codes, scales and queue = sw194.to_b of the whole row at that moment, bytes')
    M8.E=os.path.dirname(o)+'/';[os.replace(o+k,os.path.dirname(o)+'/c158.jsonl'+k) for k in('.j107.npz','.r157.npz','.s158.npz')];M8.check('c158');import shutil;q=os.environ.get('C158_KEEP');q and [shutil.copy(os.path.dirname(o)+'/c158.jsonl'+k,q) for k in('.j107.npz','.r157.npz','.s158.npz')];print('[cpu] glue PASS')
if __name__=='__main__': dict(wid=wid,kern=kern,compile=comp,dry=lambda:dry(sys.argv[2]))[sys.argv[1]]()
