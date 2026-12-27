"""cpu159b.py (container, CPU): tests of step 159 B (middle widths)
  kern    the kernel sources of kern158.py run program by program (trishim190.py): one toy layer of 8 heads (first store 8 bit, last 2 2 3 4 6 8 3 2, middle 6 and 4), 4 rows, 8 steps, closed loop of state159b.step159 and convert. Heads take the paths 8>6>4>last, 8>4>last, 8>6>last, 8>last, none at steps 2, 4, 6.
          Against the UNCHANGED sw194.step_sw / to_b run as a CHAIN (whole rows; the second store of one run is the first store of the next): read values, codes, scales, queue of every head after every step, bit for bit; writes counted by the kernels = the paths
  dry S   joint159b.py on spec S up to the first call of the engine
  joint159b.py cpu159b -> go(): cpu158.go's stubs with gates over all stores, whole driver on c159b, every conversion against an own encode of the whole layer from the head's stored codes, then mk159b.py check"""
import os,sys,json,types
def kern():
    sys.argv=sys.argv[:1];import numpy as np,torch,sw194 as S,trishim190 as TR,test190s1 as TS,fitref168,state158 as X8,state159b as X9;from sw194 import C,BN,G,K,V,QN,W,d170,ls126
    torch.set_grad_enabled(False);cp=torch.device('cpu');f0=TR.fake;KEEP=[]
    def fake():
        m=f0();tl=m['triton.language'];T=TR.T;tl.exp2=TR.f1(torch.exp2);tl.sqrt_rn=TR.f1(torch.sqrt);tl.broadcast_to=lambda x,s:T(x.t.expand(s),x.d);tl.extra.cuda=types.SimpleNamespace(libdevice=tl.extra.libdevice);m['triton'].next_power_of_2=lambda n:1<<(n-1).bit_length();return m
    TR.fake=fake;N0=('gdn98k','gdn98x','gdn126s','gdn190r','cmp191k');old=TR.load_mods(N0);new=TR.load_mods((*N0,'kern158'));fitref168._RF=TR.load_mods(('statequant.kernels._stepquant_triton','ref163')).ref163;k8=new.kern158;X9.K=k8
    new.gdn126s._sts=k8._sts;new.cmp191k._m0=k8._m0;new.cmp191k._comp=k8._comp;new.gdn190r._rsr=k8._rsr;k8.same()
    m,Hk,Hb,ST=4,4,8,8;LB=[2,2,3,4,6,8,3,2];g=torch.Generator().manual_seed(0);wt=lambda:torch.rand(Hb,K,generator=g)+.5;cc=lambda:(torch.rand(1,Hb,3,generator=g)*torch.tensor([-.03,.5,.5])).numpy().astype(np.float32);PL={8:(torch.tensor([8]*Hb),wt(),cc(),(C.KAP,C.TAU)),6:(torch.tensor([6]*Hb),wt(),cc(),(127.,.05)),4:(torch.tensor([4]*Hb),wt(),cc(),(127.,.05)),0:(torch.tensor(LB),wt(),cc(),(C.KAP,C.TAU))}      # 0 = last
    UT=TS.tables(None,1,Hb);per=old.gdn126s.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':',1)[0]))['auto_max']);d170.NLAY[0]=1;KEYS=('codes','aux')+QN;raw=lambda t:t.contiguous().reshape(-1).view(torch.uint8);S.LIM={};S.COPY=False;z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t);kap0=(C.KAP,C.TAU)
    def setup(md,a,b,store,s0):
        S.K9=C.K9=md.cmp191k;S.G9=BN.G9=md.gdn190r;bA,wA,cA,kA=PL[a];lay={0:G.Lay(bA,wA,cp)};ss=types.SimpleNamespace(lay=lay,dev=cp,base=types.SimpleNamespace(plan={0:(bA,wA)},_pd={},group=32));d=dict({q:store[q].clone() for q in KEYS},f32=z(m,Hb,K,V),mode=torch.tensor([2,2,2,1],dtype=torch.int32));KEEP.extend([lay,d,ss])
        C.CO=cA;C.KAP,C.TAU=kA;C.CS.clear();C.BUF.clear();BN.S.ut=[UT[:,0].contiguous()];BN.S.st=z(1,m,Hb,3);BN.S.writes={r:0 for r in range(m)};ls126._C.clear();d170.TT=d170.SB=torch.arange(m,dtype=torch.int32)*7+37+s0
        S.alloc(ss,m,{0:PL[a][:2]},{0:PL[b][:2]},cA,PL[b][2],kA,PL[b][3]);KEEP.append(W.L);W.sw={};return ss,d,lay
    def step(md,fn,d,lay,s): inp=TS.inputs(m,Hb,Hk,cp,100+s);o=torch.zeros(m*Hb,V,dtype=torch.bfloat16);fn(md.gdn126s,None,0,*inp,o,lay[0],d,z(m,Hb,K,V),True,m,Hb,Hk,K,V,8,4,{},per);return o.view(m,Hb,V).clone()
    XL={w:-torch.rand(Hb,generator=g)*.06 for w in(6,4)}
    lay0={w:G.Lay(PL[w][0],PL[w][1],cp) for w in PL};head=lambda e,w,r,h:[raw(e['codes'][r,lay0[w].heads[h][1]:lay0[w].heads[h][1]+lay0[w].heads[h][3]]),raw(e['aux'][r,lay0[w].heads[h][2]:lay0[w].heads[h][2]+lay0[w].heads[h][4]]),*(raw(e[q][r][:,h]) for q in QN)]
    src=TS.make_layer([8]*Hb,m,cp,5)[1]
    def chain(P):
        """P = ((step, width), ..): whole rows 0 1 2 take this path in runs of the old code -> [(output, store, width)] per step"""
        out=[];cur,st,at=8,src,0;Q=list(P)
        while True:
            t,nx=Q.pop(0) if Q else (ST,0);ss,d,lay=setup(old,cur,nx,st,at)
            for s in range(at,t):
                if cur in XL:      # the loss: column scales of rows 0 1 2, head by head
                    for r in range(3):
                        for h in range(Hb): ao=lay[0].heads[h][2];v=d['aux'][r,ao+128:ao+256];d['aux'][r,ao+128:ao+256]=(v.float()*(1+XL[cur][h])).half()
                out.append((step(old,S.step_sw,d,lay,s),{q:d[q].clone() for q in KEYS},cur))
            if t==ST: break
            for r in range(3): S.to_b(ss,{0:d},r)
            st={q:(W.d[0][q].clone() if q!='aux' else W.d[0][q].clone()) for q in KEYS}
            for q in KEYS: st[q][3]=0
            cur,at=nx,t
        return out
    A3=((2,6),(4,4),(6,0));B3=((2,4),(6,0));C3=((2,6),(4,0));D3=((4,0),);N=();who={1:[A3,B3,A3,C3,D3,N,D3,C3],2:[A3,A3,A3,C3,((2,0),),((2,0),),A3,A3],0:[N]*8};ref={p:chain(p) for p in(A3,B3,C3,D3,((2,0),),N)}
    # mine
    ss,d,lay=setup(new,8,0,src,0);C.KAP,C.TAU=PL[8][3];eng=types.SimpleNamespace(state_store=ss);sl=types.SimpleNamespace(state={'S':{0:d}},items=[dict(_gen=[],x=dict(rid=r)) for r in range(m)]);X9.clear();X9.X.eng=eng;last=np.array(LB)
    for w in(6,4): X9.middle(ss,m,f'U{w}',{0:PL[8][:2]},{0:PL[w][:2]},PL[w][2],PL[w][3],(last<w)[None],XL[w].numpy()[None])
    X9.alloc(ss,m);ck={};bad=[];tally=lambda k,e,ok:ck.setdefault(k,[]).append(ok);n=e=0;P=X9.stores({0:d});num={8:0,0:1,6:2,4:3}
    for s in range(ST):
        for r in who:
            for w in(6,4,0):
                hs=[h for h in range(Hb) if (s,w) in who[r][h]]
                if hs: X9.convert(eng,sl,r,(hs,w or None),100+s,True,tally,bad)
        o=step(new,X9.step159,d,lay,s)
        for r in list(X9.V2.U.pend): tally('kernel decode = torch decode of whichever store',0,torch.equal(C.BUF['Y'][r],X9.V2.U.pend.pop(r)))
        for r in who:
            for h in range(Hb):
                ro,rs,w=ref[who[r][h]][s];n+=1;e+=not torch.equal(o[r,h],ro[r,h]) or not all(torch.equal(a,b) for a,b in zip(head(P[num[w]][1][0],w,r,h),head(rs,w,r,h))) or int(X9.X.at[0][r,h])!=num[w]
    arr=np.where(X9.X.arr>=100,X9.X.arr-100,X9.X.arr);arr[0]=0;want=X9.writes(arr,[0]*m,[ST]*m);want[:,3]=0;cnt=[C.CS[0][1],W.cs[0],*(q.cs[0] for q in X9.X.M)];wr=all((c[...,0].numpy()==want[k][:,0]).all() for k,c in enumerate(cnt));df=not torch.equal(ref[A3][7][0][1],ref[N][7][0][1]) and not torch.equal(ref[A3][7][0][1],ref[B3][7][0][1])
    # negative control: a head compared with another path must differ
    neg=sum(not torch.equal(o[r,h],ref[N][7][0][r,h]) for r in(1,2) for h in range(Hb) if who[r][h])
    print(f'[kern] {n} head-steps against chains of the unchanged code: {e} differ; writes by the kernels = the paths {wr}; checks inside',{k:(len(v),all(v)) for k,v in ck.items()},'; the paths differ from each other',df,f'; {neg} moved heads differ from the unmoved run');assert e==0 and wr and df and neg==15 and not bad and all(all(v) for v in ck.values());print('[kern] PASS')
def dry(q):
    import torch;d=json.load(open('/SSD/actquant_rloop/E-0191/specs/'+q+'.json'));os.environ.update(E93_MF=str(len(d['rows'])),E191_CMP=d['cmp']);sys.argv=['joint159b.py','--spec',f'/SSD/actquant_rloop/E-0191/specs/{q}.json','--out','/tmp/dry']
    import joint159b,tap157;t,F=joint159b.text();g=dict(__name__='drv',__file__=F);exec(compile(t,q,'exec'),g);joint159b.wrap(g)
    class Done(Exception): pass
    def bm(): g['BN'].install();raise Done
    g['BN'].main=bm
    try: g['main']();raise SystemExit('the engine was never called')
    except Done: assert tap157.T.rows==d['rows'];print('[cpu dry]',q,len(d['rows']),'rows PASS',flush=True)
def go(Mo):
    """cpu158.go with the stubs of the layer step over all stores"""
    import inspect,cpu158,torch,state159b as S9;s=inspect.getsource(cpu158.go)
    def rep(a,b,k=1):
        nonlocal s;assert s.count(a)==k,(s.count(a),a);s=s.replace(a,b)
    rep('mk158 as M8','mk159b as M8');rep("Mo.S158.X.hb]).mean(0)","Mo.S158.X.at]).mean(0)");rep("[h.float().mean(1) for h in","[(h>0).float().mean(1)+.5*(h>2).float().mean(1)-.6*(h==2).float().mean(1) for h in")
    rep("ga,gb=Mo.S158.gates(q,st[q]);C.CS.setdefault(q,(None,z(N,32,5)))[1][...,0]+=ga>=2;W.cs[q][...,0]+=gb>=2;assert not ((ga>=2)&(gb>=2)).any() and bool(((ga>=2)|(gb>=2))[live].all())","G_=Mo.S158.gates(q,st[q]);[c_[...,0].add_(g_>=2) for c_,g_ in zip((C.CS.setdefault(q,(None,z(N,32,5)))[1],W.cs[q],*(m_.cs[q] for m_ in Mo.S158.X.M)),G_)];assert bool((sum((g_>=2).int() for g_ in G_)[live]==1).all()) and int(sum((g_>=2).int() for g_ in G_).max())<=1")
    rep("C.BUF['Y'][r]=torch.where((gb[r]>=2)[:,None,None],SW.mat(W.L[23],W.d[23],r,23,int(d170.TT[r])-1),SW.mat(lay[23],st[23],r,23,int(d170.TT[r])-1))","C.BUF['Y'][r]=Mo.S158.own_mat(Mo.S158.stores(st),r,23,int(d170.TT[r])-1,True)")
    i=s.index("    def convert(eng,sl,r,heads,nn,*a):");j=s.index("    S8.convert=convert;ns=");s=s[:i]+'''    def convert(eng,sl,r,g,nn,*a):      # against one encode of the whole layer by sw194's own call, from the head's stored codes, queue from its own store
        heads,w=g if isinstance(g,tuple) else (g,None);P=S8.stores(sl.state['S']);t=int(d170.TT[r])-1;to=1 if w is None else 2+S8.X.wid.index(w);T=(None,W,*S8.X.M)[to];by={};want={}
        for x in(range(768) if heads is None else heads): by.setdefault(x//32,[]).append(x%32)
        for q,hs in by.items():
            M=torch.zeros(32,128,128);Q={}
            for h in hs:
                k=int(S8.X.at[q][r,h]);L,d=P[k];M[h]=SW.mat(L[q],d[q],r,q,t)[h];Q[h]={v:d[q][v][r][:,h].clone() for v in QN}
            d=dict(codes=torch.zeros_like(T.d[q]['codes'][:1]),aux=torch.zeros_like(T.d[q]['aux'][:1]),f32=M[None]);kp=dict(d170.CUR);d170.CUR.update(layer=q,t=t);S8.R.ls126._write(T.stub,{'S':{q:d}},[torch.tensor([0])]);d170.CUR.update(kp);want[q]=(d,Q)
        e=cv(eng,sl,r,g,nn,*a)
        for q,hs in by.items():
            for h in hs: _,c,o,nb,na=T.L[q].heads[h];y=T.d[q];d,Q=want[q];assert torch.equal(y['codes'][r,c:c+nb],d['codes'][0,c:c+nb]) and torch.equal(y['aux'][r,o:o+na],d['aux'][0,o:o+na]) and all(torch.equal(y[v][r][:,h],Q[h][v]) for v in QN),('not one encode of the stored codes',r,q,h);n[1]+=1
        n[0]+=1;return e
'''+s[j:]
    rep("codes, scales and queue = sw194.to_b of the whole row at that moment, bytes","codes and scales = one encode of what the store of each head held, queue = the queue there, bytes")
    s=s.replace('c158','c159b').replace('C158_KEEP','C159_KEEP').replace("'.s158.npz'","'.s159.npz'").replace("[cpu] glue PASS","[cpu] glue 159b PASS");ns=dict(vars(cpu158));exec(s,ns);ns['go'](Mo)
if __name__=='__main__': dict(kern=kern,dry=lambda:dry(sys.argv[2]))[sys.argv[1]]()
