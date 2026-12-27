"""test193.py [all] | dry SPEC.. (T187_PACK=1: text for the packed KV store) (container, CPU): kappa 2 of step 193 (joint193.py, joint193e.py, joint193w.py, refill193.py) against the parent arms C = joint190.py and Y = joint187.py. test187.py's harness (read at run time, not edited)
  loop    12 rows (arm E) and 6 (arm W), 3 slots, real driver text, refill loop, ledger, stores, conversions, checks; stub model and layer steps: for each arm the parent P, the new driver with kappa 1, and with kappa 2. kappa 1 = P bit for bit (tokens, records, bytes, crc of every store and of the KV at every block), A_log untouched, no function of the engine wrapped;
          kappa 2: A_log + ln 2 in all 24 x 32 heads before the prompt, everything else = P (one token history)
  prompt  24 real Qwen3_5GatedDeltaNet modules of transformers under statequant.apply with chunk169's 128-token pieces and the 8-bit codec, prompt of 300 tokens: state handed to the codec at every piece end, and the read values, against a plain fp64 recurrence from the state carried in
          S_t = a^2 S_(t-1); S_t += b k (v - k^T S_t)^T, a = exp(g of the ORIGINAL A_log); joint193's own check of g on, and a control (A_log put back in the middle) that it must refuse
  kern    the writes by the SOURCES of the kernels run program by program, W's own step (xl_layer + state179.step159), layers 0, 11, 23, 4 rows, 6 writes; g from the same real module's forward (one token). Rows 0 and 2 go down 8 > 6 > 4 > 3 > 2 in the middle, row 1 stays at 8 bit, row 3 is an exact fp32 state. The twin = the same stored bytes written with the original g
          every head-write against the fp64 target of the same stored bytes: matrix (a^2 (M - b k k^T M) + oldest queue entry), queue (a^2 (p - b k k^T p) in FP8, the new entry b k without a), read value, fp32 state; the codec's error must be the twin's own, by width, and apart for the first writes after a change of width
NOT covered: compiled kernels, captured graph, the fused write, memory: smokes s179e, s179v, s179ke, s179kv (they check g in the captured graph)"""
import os,sys,json,subprocess,types,math
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);F5=os.path.join(HERE,'test187.py');_u=open(F5).read();W9_=os.environ.get('T193_DIR','/tmp/test193');os.environ['T187_DIR']=W9_
NEW=dict(joint187='refill187',joint190='refill190',joint193e='refill193',joint193w='refill193')
def _q5(a,b):
    global _u
    assert _u.count(a)==1,('test187.py has changed',_u.count(a),a);_u=_u.replace(a,b)
_q5("M=__import__('refill187' if d=='joint187' else 'refill179w');","M=__import__(NEW.get(d,'refill179w'));");_q5("if d not in('joint179w','joint187'): return M,g","if d not in('joint179w','joint187','joint193w'): return M,g");_q5("S['driver']=='joint187' and named(g)","S['driver'] in('joint187','joint193w') and named(g)")
_a5,_b5=__name__,__file__;__name__='test187_part';__file__=F5;exec(compile(_u,F5,'exec'),globals());__name__,__file__=_a5,_b5;W=W9_
stub0=stub
def toy():
    """what edit() looks for: 24 state layers"""
    import torch
    class ToyGatedDeltaNet(torch.nn.Module):
        def __init__(s,i): super().__init__();s.A_log=torch.nn.Parameter((torch.linspace(-4,2,32)+.1*i).bfloat16(),requires_grad=False);s.dt_bias=torch.nn.Parameter(torch.zeros(32).bfloat16(),requires_grad=False)
    return torch.nn.ModuleList([ToyGatedDeltaNet(i) for i in range(24)])
TOY=[]
def stub(g,d,rows,N,out):
    """+ a model with state layers; for arm C / E (one store) the loss code's counters and the matrix the kernel reads, as the engine makes them"""
    stub0(g,d,rows,N,out);BR=g['BR'];l0=BR.lib97.load;TOY.append(toy());BR.lib97.load=lambda:(TOY[0],*l0()[1:])
    if d in('joint190','joint193e'):
        b0=g['EI'].build
        def build(*a,**k):
            eng,c=b0(*a,**k);s0=eng.step;lay=eng.state_store.lay
            def step(sl,toks,m=None):
                S=sl.state['S'];Y=g['C'].BUF.setdefault('Y',__import__('torch').zeros(N,32,128,128));keep=[S[q]['aux'].clone() for q in range(24)]
                for q in range(24): g['xl_layer'](q,lay[q],S[q]);assert __import__('torch').equal(S[q]['aux'],keep[q]),'the loss code changed the store'
                for r in range(N):
                    if sl.items[r] is not None: Y[r]=g['R'].SWM.mat(lay[23],S[23],r,23,int(g['d170'].TT[r])-1)
                return s0(sl,toks,m)
            f0=eng.slice_cls
            def slices(e,T):      # the harness's prompt leaves the one store empty: codes of the row's own
                import torch;sl=f0(e,T);j0=sl.join
                def join(r,c1,L):
                    j0(r,c1,L);n=torch.Generator().manual_seed(1000+g['RF'].at[r])
                    for q in range(24): d_=sl.state['S'][q];d_['codes'][r]=torch.randint(1,255,d_['codes'][r].shape,generator=n).to(torch.uint8);d_['aux'][r]=(.05+.1*torch.rand(d_['aux'][r].shape,generator=n)).half()
                sl.join=join;return sl
            eng.slice_cls=slices;eng.step=step;return eng,c
        g['EI'].build=build
def spec5(a,k,par=False):
    """the harness's rows as arm E / W (par: as its parent); meta.kappa in both, so that the files can be compared"""
    if a=='W': S=json.loads(json.dumps(build()['d']));S=spec(S);S.update(driver='joint187' if par else 'joint193w',rows=[S['rows'][i] for i in(1,4,7,9,10,11)])      # both rows with a cap among them; all 12 take over 13 min a run
    else: S=spec3('p');S.update(mf=3,driver='joint190' if par else 'joint193e',cmp='U8z',codec='comp',kvsign=1);[x['meta'].update(res='NONE',gate=1) for x in S['rows']]
    par or S.update(kappa=k);[x['meta'].update(kappa=1) for x in S['rows']];k==2 and [x['meta'].update(kappa=2) for x in S['rows']];return S
def oneh(k,f,o):
    import torch,joint193;os.environ['K193_CHK']='0';S=json.load(open(f));onew(k,f,o);A=[m.A_log.data for m in TOY[0]];B=[m.A_log.data for m in toy()];n=sum(a.numel() for a in A)
    if S.get('kappa')==2: assert all(a.dtype==torch.float32 and torch.equal(a,(b.double()+math.log(2)).float()) for a,b in zip(A,B)) and len(joint193.K2.mods)==24;print(f'[test193] {k}: A_log = the checkpoint\'s + ln 2 in {n} heads PASS')
    else: assert all(torch.equal(a,b) and a.dtype==b.dtype for a,b in zip(A,B)) and not joint193.K2.mods;print(f'[test193] {k}: A_log of {n} heads untouched PASS')
# ---------------------------------------------------------------- the real layer
def real(n,hid=64,seed=0):
    import torch;from transformers.models.qwen3_5 import modeling_qwen3_5 as Q;torch.manual_seed(seed);cf=types.SimpleNamespace(hidden_size=hid,linear_num_value_heads=32,linear_num_key_heads=16,linear_key_head_dim=128,linear_value_head_dim=128,linear_conv_kernel_dim=4,hidden_act='silu',rms_norm_eps=1e-6,layer_types=['linear_attention']*n)
    M=torch.nn.ModuleList([Q.Qwen3_5GatedDeltaNet(cf,i) for i in range(n)]).to(torch.bfloat16)
    for m in M: m.A_log.data=torch.linspace(-7,-.2,32)[torch.randperm(32)].bfloat16();m.dt_bias.data=torch.randn(32).mul(.3).bfloat16()      # decays of about .55 to .999, as fast and slow heads
    return Q,M
def fake(step):
    """what joint193.hook wraps"""
    B=types.SimpleNamespace(install=lambda:None,EI=types.SimpleNamespace(build=lambda model:'built'),ls126=types.SimpleNamespace(step_ls=step));return B,types.SimpleNamespace(bad=[])
def on(M,step=None):
    """the edit through hook(), install, build as in a driver"""
    import joint193 as J3;os.environ['K193_CHK']='1';B,J=fake(step);J3.hook(dict(kappa=2,rows=[dict(meta=dict(kappa=2))]),B,J);B.install();assert B.EI.build(M)=='built';return J3,B,J
def g64(m,A0,a): import torch;return -A0.double().exp()*torch.nn.functional.softplus(a.double()+m.dt_bias.double())
def prompt():
    import torch;torch.set_grad_enabled(False);S=spec5('W',2);f=W+'/p.spec.json';json.dump(S,open(f,'w'));env(S);sys.argv=['refill193.py','--spec',f,'--out',W+'/p','--no-graph'];load(S)
    import trishim190 as TR,fitref168,statecodecs as SC,statequant,chunk169,d170;from statequant.methods_ext.gga import PureWrite;f0=TR.fake
    def fk():
        m=f0();tl=m['triton.language'];t=TR.T;tl.exp2=TR.f1(torch.exp2);tl.sqrt_rn=TR.f1(torch.sqrt);tl.broadcast_to=lambda x,s:t(x.t.expand(s),x.d);tl.extra.cuda=types.SimpleNamespace(libdevice=tl.extra.libdevice);m['triton'].next_power_of_2=lambda n:1<<(n-1).bit_length();return m
    TR.fake=fk;fitref168._RF=TR.load_mods(('statequant.kernels._stepquant_triton','ref163')).ref163;assert chunk169.CK['on']==128
    Q,M=real(24);A0=[m.A_log.data.clone() for m in M];pl={q:(torch.as_tensor(np.asarray(b)),torch.as_tensor(np.asarray(w)).float()) for q,(b,w) in torch.load(PT['U8'],map_location='cpu',weights_only=False)['plan'].items()};REC=[];IN={}
    class Base:
        name='U8';plan=pl;needs_calibration=False
        def quantize(s,X,l): d170.CUR.update(layer=l,t=len([1 for r in REC if r[0]==l]));Y=SC.fit_codes(X,*pl[l],32,None)[0];REC.append((l,X.clone(),Y.clone()));return Y
    T=300;x=torch.randn(1,T,64).bfloat16();LOOK=(0,11,23);op=Q.torch_chunk_gated_delta_rule
    def tap(*a,**k): IN['now']=dict(zip(('q','k','v'),a),**k);r=op(*a,**k);IN['now']['o']=r[0];return r
    J3,B,J=on(M);a_={}
    for q in LOOK: M[q].in_proj_a.register_forward_hook(lambda m,i,o,q=q:a_.__setitem__(q,o.clone()))
    Q.torch_chunk_gated_delta_rule=tap;PIE={}
    with statequant.apply(M,PureWrite(Base())):
        c_=Q.torch_chunk_gated_delta_rule
        for q in range(24):
            D=[]
            c0=c_.orig
            def rec(*a,_c=c0,_d=D,**k): r=_c(*a,**k);_d.append(IN.pop('now'));return r
            c_.orig=rec;M[q](x);c_.orig=c0;PIE[q]=D
        J3.K2.n+=1;J3.K2.sum-=1;J3.finish(W+'/p',J);good=not J.bad      # no decoding here: its counters are filled by hand, the prompt's are real
        M[5].A_log.data=A0[5].float();J.bad.clear();J3.K2.off.clear();M[5](x);J3.K2.A1[5]=M[5].A_log.data.clone();J3.finish(W+'/p2',J);refused=len(J.bad)==1
    e2=e1=eo=0.;n=0;big=[]
    for q in LOOK:
        R=[r for r in REC if r[0]==q][:3];g=g64(M[q],A0[q],a_[q])[0];S_=torch.zeros(32,128,128,dtype=torch.float64);t=0;assert len(R)==len(PIE[q])==3
        for (_,X,Y),p in zip(R,PIE[q]):
            Z={};nn=lambda z:z.double()*(z.double().square().sum(-1,keepdim=True)+1e-6).rsqrt();k=nn(p['k'][0]).repeat_interleave(2,1);u=nn(p['q'][0]).repeat_interleave(2,1)/128**.5;v=p['v'][0].double();b=p['beta'][0].double();o=torch.zeros(len(v),32,128,dtype=torch.float64)
            for kp in(1,2):
                s=S_.clone()
                for i in range(len(v)):
                    s=s*(kp*g[t+i]).exp()[:,None,None];s=s+k[i][:,:,None]*(b[i][:,None]*(v[i]-(s*k[i][:,:,None]).sum(1)))[:,None]
                    if kp==2: o[i]=(s*u[i][:,:,None]).sum(1)
                Z[kp]=s
            rel=lambda z:((X[0].double()-z).norm()/z.norm()).item();e2=max(e2,rel(Z[2]));big.append(rel(Z[1]));eo=max(eo,((p['o'][0].double()-o).norm()/o.norm()).item());n+=len(v);t+=len(v);S_=Y[0].double()
        assert t==T
    ok=good and refused and e2<1e-4 and eo<6e-3 and min(big)>.05;print(f'[test193] prompt: {n} tokens of 3 real layers in pieces of 128, 128, 44, state carried through the 8-bit codec: state at the piece ends against fp64 with a^2: largest relative distance {e2:.1e} (against fp64 with a: at least {min(big):.2f}); read values {eo:.1e} (bf16); joint193\'s check of g in 24 layers passes {good}, refuses A_log put back in one layer {refused}:','PASS' if ok else 'FAIL',flush=True);sys.exit(not ok)
def kern5():
    import torch;torch.set_grad_enabled(False);cp=torch.device('cpu');S=spec5('W',2);f=W+'/k.spec.json';json.dump(S,open(f,'w'));env(S);sys.argv=['refill193.py','--spec',f,'--out',W+'/k','--no-graph'];M_,g=load(S);import trishim190 as TR,test190s1 as TS,fitref168;f0=TR.fake
    def fk():
        m=f0();tl=m['triton.language'];T=TR.T;tl.exp2=TR.f1(torch.exp2);tl.sqrt_rn=TR.f1(torch.sqrt);tl.broadcast_to=lambda x,s:T(x.t.expand(s),x.d);tl.extra.cuda=types.SimpleNamespace(libdevice=tl.extra.libdevice);m['triton'].next_power_of_2=lambda n:1<<(n-1).bit_length();return m
    TR.fake=fk;md=TR.load_mods(('gdn98k','gdn98x','gdn126s','gdn190r','cmp191k','kern158'));fitref168._RF=TR.load_mods(('statequant.kernels._stepquant_triton','ref163')).ref163
    C,BN,d170,XL,S9,V2=(g[k] for k in('C','BN','d170','XL','S158','V2'));Gd=__import__('gdn126');SW=V2.SW;m=4;ST=6;LQ=(0,11,23);C.K9=SW.K9=md.cmp191k;BN.G9=SW.G9=md.gdn190r;S9.K=S9.S8.K=md.kern158;md.gdn126s._sts,md.cmp191k._m0,md.cmp191k._comp,md.gdn190r._rsr=(getattr(md.kern158,n) for n in('_sts','_m0','_comp','_rsr'))
    form=lambda f:{q:(torch.as_tensor(np.asarray(b)),torch.as_tensor(np.asarray(w)).float()) for q,(b,w) in torch.load(f,map_location='cpu',weights_only=False)['plan'].items()};pl=form(PT['U8']);p2=form(PT['A2']);lay={q:Gd.Lay(*pl[q],cp) for q in range(24)};z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t);st={};mo=torch.tensor([2,2,2,0],dtype=torch.int32);gen=torch.Generator().manual_seed(3)
    for q in range(24): src=TS.make_layer([8]*32,m,cp,100+q)[1] if q in LQ else st[0];st[q]=dict({n:src[n].clone() for n in KEYS},f32=.2*torch.randn(m,32,128,128,generator=gen) if q in LQ else None,mode=mo.clone())
    d170.TT=d170.SB=torch.arange(m,dtype=torch.int32)*7+37;UT=TS.tables(None,24,32);BN.S.ut=[UT[:,q].contiguous() for q in range(24)];BN.S.st=z(24,m,32,3);BN.S.writes={r:0 for r in range(m)};C.CS.clear();C.BUF.clear();per=md.gdn126s.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':',1)[0]))['auto_max'])
    sl=types.SimpleNamespace(state={'S':st},items=[dict(_gen=[],x=dict(rid=r)) for r in range(m)],lens=torch.zeros(m,dtype=torch.long));c2,ka,ta=cfile(C,'A2');ss=types.SimpleNamespace(lay=lay,dev=cp,base=types.SimpleNamespace(plan=pl,_pd={},group=32));SW.LIM={};SW.COPY=False;SW.alloc(ss,m,pl,p2,C.CO,c2,(C.KAP,C.TAU),(ka,ta));S9.W.sw={};S9.menu(S);S9.build_mid(ss,m,S['mid']);S9.alloc(ss,m);S9.X.eng=eng=types.SimpleNamespace(state_store=ss)
    XL.X=np.zeros((m,24,32),np.float32);XL.on=np.ones(m,bool);XL.m=torch.ones(m);XL.lay=lay;XL.acc=z(6,24,m,32);cur=np.full((m,24,32),8)
    Q,ML=real(24,seed=5);A0=[x.A_log.data.clone() for x in ML]
    def own(GS,s,q,qc,kc,vc,gc,bc,o,L,d,*a): g['xl_layer'](q,L,d);S9.step159(GS,s,q,qc,kc,vc,gc,bc,o,L,d,*a)
    J3,B,J=on(ML,own);A_=[None];[x.in_proj_a.register_forward_hook(lambda _m,_i,o:A_.__setitem__(0,o.clone())) for x in ML];got=[None]
    def cap(q_,k_,v_,g=None,beta=None,**k): got[0]=g;return torch.zeros_like(v_),None
    Q.torch_chunk_gated_delta_rule=Q.torch_recurrent_gated_delta_rule=cap
    f8=lambda b,s:b.view(torch.float8_e4m3fn).double()*s.double()[...,None];nn=lambda x:x.double()*(x.double().square().sum(-1,keepdim=True)+1e-6).rsqrt();mats=lambda q,t:torch.stack([S9.own_mat(S9.stores(st),r,q,int(t[r])).double() for r in range(3)]);live=[(r,h) for r in range(3) for h in range(32)]
    def queue(q):
        o={}
        for r,h in live: k=int(S9.X.at[q][r,h]);d=S9.stores(st)[k][1][q];o[r,h]=(f8(d['qp'][r,:,h],d['qps'][r,:,h]),f8(d['qv'][r,:,h],d['qvs'][r,:,h]),d['qp'][r,-1,h].clone())
        return o
    E={};F={};bad=[];RO={False:[],True:[]};enc8=lambda x:(lambda c:(x/c).to(torch.float8_e4m3fn).double()*c)(x.abs().amax(-1,keepdim=True)/448);qm=fx=0.;low=1e9
    for s in range(ST):
        was=cur.copy()
        for r,lag in((0,0),(2,1)):
            mv={}
            for q in LQ:
                for h in range(32):
                    w=plan(h,s-lag)
                    if w and S9.X.use[WS.index(w)][q,h] and w<cur[r,q,h]: mv.setdefault(w,[]).append(q*32+h);cur[r,q,h]=w
            for w,hs in mv.items(): S9.convert(eng,sl,r,(hs,w),1000+s)
        for q in LQ:
            qc,kc,vc,_,bc=TS.inputs(m,32,16,cp,1000*q+s);ML[q](torch.randn(m,1,64,generator=gen).bfloat16());gc=got[0].reshape(-1).contiguous();g0=g64(ML[q],A0[q],A_[0])[:,0];go=(-A0[q].float().exp()*torch.nn.functional.softplus(A_[0].float()+ML[q].dt_bias)).reshape(-1).contiguous();assert (gc-2*go).abs().max()<=1e-5*go.abs().max()
            M0=mats(q,d170.TT-1);q0=queue(q);f0_=st[q]['f32'][3].double();P=S9.stores(st);keep=[{x:e[q][x].clone() for x in KEYS} for _,e in P];kf=st[q]['f32'].clone();R={}
            for tw,gg in((True,go),(False,gc)):      # the twin first, then the bytes put back
                O=torch.zeros(m*32,128,dtype=torch.bfloat16);SS=z(m,32,128,128);cn=[[x.clone() for x in(C.CS[q][1],BN.S.st)]] if tw and q in C.CS else []
                (own if tw else B.ls126.step_ls)(md.gdn126s,None,q,qc,kc,vc,gg,bc,O,lay[q],st[q],SS,True,m,32,16,128,128,8,4,{},per);R[tw]=(mats(q,d170.TT),queue(q),O.view(m,32,128).double(),st[q]['f32'][3].double())
                if tw:
                    for (_,e),b in zip(P,keep): [e[q][x].copy_(b[x]) for x in KEYS]
                    st[q]['f32'].copy_(kf)
            k=nn(kc.view(m,16,128)).repeat_interleave(2,1);u=nn(qc.view(m,16,128)).repeat_interleave(2,1)/128**.5;v=vc.view(m,32,128).double();b=bc.view(m,32).double()
            def tgt(r,h,kp):
                a=(kp*g0[r,h]).exp();bk=b[r,h]*k[r,h];Mx=M0[r,h];p,vq,_=q0[r,h];A=a*(Mx-bk[:,None]*(k[r,h]@Mx)[None]);pq=a*(p-(p@k[r,h])[:,None]*bk[None]);return A+torch.outer(pq[0],vq[0]),pq,A,bk,vq
            for r,h in live:
                X2,p2_,A2_,bk,vq=tgt(r,h,2);X1,*_=tgt(r,h,1);w=int(cur[r,q,h]);n=X2.norm();e=((R[False][0][r,h]-X2).norm()/n).item();t=((R[True][0][r,h]-X1).norm()/X1.norm()).item();E.setdefault(w,[]).append((e,t));was[r,q,h]!=w and F.setdefault(w,[]).append((e,t));d=X2-X1;sl_=((R[False][0][r,h]-X1)*d).sum()/d.square().sum()
                if d.norm()>2*e*n: low=min(low,sl_.item())
                E.setdefault(('s',w),[]).append((((R[False][0][r,h]-X1)*d).sum().item(),((R[True][0][r,h]-X1)*d).sum().item(),d.square().sum().item()))
                pn,vn,raw=R[False][1][r,h];qe=((pn[:7]-p2_[1:]).abs()/p2_[1:].abs().amax(1,keepdim=True)).max().item();qm=max(qm,qe);nw=((pn[7]-bk).abs().max()/bk.abs().max()).item();qm=max(qm,nw);torch.equal(raw,R[True][1][r,h][2]) or bad.append(('new entry',s,q,r,h));torch.allclose(vn[:7],vq[1:]) or bad.append(('v queue',s,q,r,h))
                
                for kp,tw in((2,False),(1,True)):      # read value: the matrix as decoded, the queue as rounded (the oldest entry has left it: rounded here by the kernel's rule), the new write whole
                    _,pt,At,*_=tgt(r,h,kp);rd=u[r,h]@At+(torch.cat([enc8(pt[:1]),R[tw][1][r,h][0][:7]])@u[r,h])@vq+(bk@u[r,h])*v[r,h];RO[tw].append(((R[tw][2][r,h]-rd).norm()/rd.norm()).item())
            for kp,tw in((2,False),(1,True)):
                a=(kp*g0[3]).exp();Z=f0_*a[:,None,None];Z=Z+k[3][:,:,None]*(b[3][:,None]*(v[3]-(Z*k[3][:,:,None]).sum(1)))[:,None];fx=max(fx,((R[tw][3]-Z).norm()/Z.norm()).item())
        d170.TT.add_(1);print('[test193 kern] write',s+1,'head-writes',{w:len(x) for w,x in E.items() if not isinstance(w,tuple)},flush=True)
    K2=J3.K2;ro,rt=np.array(RO[False]),np.array(RO[True]);gk=float(K2.dec[list(LQ)].max());ok=not bad and set(E)>={8,*WS} and qm<.07 and np.median(ro)<1.2*np.median(rt)+1e-4 and ro.max()<1.5*rt.max() and fx<1e-5 and gk<1e-5 and int(K2.n[0])==ST and low>.5
    for w in(8,*WS):
        e,t=np.array(E[w]).T;c,c0,d=np.array(E['s',w]).T;pr=(c-c0).sum()/d.sum();ff=np.array(F[w]).T if w in F else None;r1=np.median(e)/np.median(t);r2=np.median(ff[0])/np.median(ff[1]) if ff is not None else 1.;ok&=.7<r1<1.4 and .6<r2<1.6 and .7<pr<1.3
        print(f'[test193] {w} bit: {len(e)} head-writes, distance of the stored matrix from fp64 with a^2, median {np.median(e):.4f}, largest {e.max():.4f} (twin, a from a: {np.median(t):.4f}, {t.max():.4f}); way from the a-target to the a^2-target gone: {c.sum()/d.sum():.3f} (1 = a^2, 0 = a), by the twin {c0.sum()/d.sum():.3f}, difference {pr:.3f}'+(f'; {len(ff[0])} first writes after a change of width {np.median(ff[0]):.4f} (twin {np.median(ff[1]):.4f})' if ff is not None else ''),flush=True)
    print(f'[test193] kernels: queue against a^2 (p - b k k^T p) and b k, largest distance {qm:.4f} of the entry\'s peak (FP8); new entry = the twin\'s, v shifted, faults {len(bad)} {bad[:3]}; read value from fp64 with a^2, median {np.median(ro):.5f}, largest {ro.max():.4f} (twin, with a: {np.median(rt):.5f}, {rt.max():.4f}); fp32 state row {fx:.1e}; g at the kernels against 2 x the original {gk:.1e}; least share of the way in a head where it shows {low:.2f}:','PASS' if ok else 'FAIL',flush=True);sys.exit(not ok)
def all193():
    import shutil,time;H=__import__('hashlib').sha256(b''.join(open(HERE+'/'+f,'rb').read() for f in('joint193.py','joint193e.py','joint193w.py','refill193.py','test193.py'))).hexdigest();fail=0
    if not(os.path.exists(W+'/src') and open(W+'/src').read()==H): shutil.rmtree(W,ignore_errors=True);os.makedirs(W);open(W+'/src','w').write(H)
    V=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');V.pop('RF_SAVE',None);J=[];R=[]
    for a in 'EW':
        for n,k,p in(('par',1,True),('off',1,False),('on',2,False)): json.dump(spec5(a,k,p),open(f'{W}/{a}{n}.json','w'));o=f'{W}/{a}{n}.jsonl';os.path.exists(o+'.ok') or J.append((a+n,['one',a+n,f'{W}/{a}{n}.json',o],o+'.ok'))
    for m in('prompt','kern'): os.path.exists(f'{W}/{m}.ok') or J.insert(0,(m,[m],f'{W}/{m}.ok'))
    while J or R:
        while J and len(R)<4: j=J.pop(0);R.append((subprocess.Popen([sys.executable,'-u',os.path.join(HERE,'test193.py'),*j[1]],stdout=open(f'{W}/{j[0]}.log','w'),stderr=subprocess.STDOUT,env=V),j))
        for q,j in list(R):
            if q.poll() is not None:
                R.remove((q,j))
                if q.returncode: fail+=1;print('[test193] FAIL',j[0],'\n'+'\n'.join(l[:900] for l in open(f'{W}/{j[0]}.log').read().splitlines()[-14:]),flush=True)
                else: open(j[2],'w').write('1')
        time.sleep(1)
    if fail: print('[test193] FAIL');sys.exit(1)
    for a in 'EW':
        for n in('off','on'):
            if n=='on':      # meta.kappa is the one field that differs by intention
                t=[json.loads(l) for l in open(f'{W}/{a}on.jsonl')];[r['meta'].update(kappa=1) for r in t];open(f'{W}/{a}onc.jsonl','w').write(''.join(json.dumps(r)+'\n' for r in t));[shutil.copy(f,f.replace(f'{a}on.jsonl',f'{a}onc.jsonl')) for f in glob.glob(f'{W}/{a}on.jsonl.*')]
            bad,k,nz,le,_=cmp(f'{W}/{a}par.json',f'{W}/{a}par.jsonl',f"{W}/{a}{dict(off='off',on='onc')[n]}.jsonl");h=lambda q:json.load(open(f'{W}/{a}{q}.jsonl.hc.json'));bad+=[] if h('par')==h(n) else ['head codes'];fail+=bool(bad)
            print(f"[test193] arm {a}, kappa {dict(off=1,on=2)[n]} against arm {dict(E='C',W='Y')[a]}: tokens {sum(le)}, {k} states and caches, {nz} record arrays{'' if n=='off' else ' (stub: one token history; only A_log differs)'}:",'the same PASS' if not bad else f'FAIL {bad[:6]}',flush=True)
    for k in('Eoff','Eon','Woff','Won','prompt','kern'): [print(l[:700]) for l in open(f'{W}/{k}.log').read().splitlines() if l.startswith(('[test193] ','[j193]'))]
    print('[test193]','FAIL' if fail else 'ALL PASS');sys.exit(bool(fail))
if __name__=='__main__':
    m=sys.argv[1:] or ['all']
    if m[0]=='one': oneh(*m[1:4])
    elif m[0]=='prompt': prompt()
    elif m[0]=='kern': kern5()
    elif m[0]=='dry1': dry9(m[1])
    elif m[0]=='dry': [subprocess.run([sys.executable,'-u',__file__,'dry1',f],check=True) for f in m[1:]]
    else: all193()
