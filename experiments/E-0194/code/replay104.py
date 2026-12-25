"""replay104.py (step 104): does early precision survive the later narrowing? Fixed texts, all rows FORCED, one text = rows E, P, W2048, W4096, W6144 of ONE batch. Driver = E-0191/code/cmp191.py on E-0187 br185.py (the deployed
engine with compensation; imported, not edited): plan HX1017, constants HX1017_u2, RSR, quad phase, 8-write FP8 queue, KV 3 bit in all rows.
  E    exact FP32 state from the first prompt token: prompt pieces not rounded (br184b.FP), then mode 0. The encode counter TT is set to what the deployed prefill leaves (one encode per piece of 128)
  P    deployed: prompt by the prefill codec, then ['rsr'] from token 1 = arm H of run194b99.sh; the state step is cmp191.step_cmp itself
  W_s  as E until s tokens of the text (prompt included) are read; then action 'narrow': the whole exact state (matrix + last 8 writes) is encoded ONCE by the prefill's own fit and packing (ls126._write = join), at phase TT - 1,
       which is the phase the next step decodes with; queue emptied, as after a prompt; then P's codec. Token s (counted from 0) is the first one read and written under the plan: n = 0
MEASURED at every token position p = the token just read:  kl = KL(E || arm) of the next-token distribution, full vocabulary, T = 1;  per layer, sums over the 32 heads of the kernel's read o (before the gate and the norm, bf16):
  tot = |o_arm - o_E|^2 / |o_E|^2   the arm's read against E's read (own queries: also what the layers below changed)
  loc = |o_arm - o_x|^2 / |o_x|^2   o_x = the same query on a shadow state that gets the arm's own keys, values and gates but is never rounded (FP32 slab of the row, idle in codec rows; P's shadow starts from E's prompt state)
OUT.r104.npz: kl [text, arm, pos] f32, tot, loc [text, arm, pos, layer] f16 (NaN before the prompt's end), arms, s, plen, rids, err [text, W arm, layer, head] = relative squared error of the one conversion
CHECKS (after the file is written): W_s = E before s (KL), codec writes per row counted by the kernel, TT equal in all rows of a text, exact prefill encoded once; smoke row W0 = 'narrow' at the prompt's end from the state the prefill handed
to its codec: bytes must equal the prefill's own codes, and its KL must equal P's.
usage: replay104.py --spec S --out O [--stat-from N]  |  spec (container: E-0191/specs/r104_{s,d,0,1}.json)  |  cpu (kernel sources on the CPU, one toy layer with HX1017's widths, weights, tables and constants; then the driver parts on the smoke spec with a stub model)"""
import os,sys,json,types,numpy as np
A='/SSD/actquant_rloop/';SW=(2048,4096,6144);END=8192;NT=32;SD=A+'E-0191/specs/'
def spec():
    """32 texts of E-0190/out/d/EE_0 (exact state, 200 non-benchmark prompts, seed set 0): more than 8,192 tokens, prompts whose texts measured the compensation constants left out; seeded draw. s: 1 text, s = 256 / 512 / 1024; d: same rows, all P, for the plain cmp191.py"""
    cal={r['group'] for i in(0,1) for r in json.load(open(SD+f'rep_HX1017_{i}.json'))['rows']};assert len(cal)==32
    G=[r for r in map(json.loads,open(A+'E-0190/out/d/EE_0.jsonl')) if len(r['prompt_ids'])+len(r['gen'])>END];n=len(G);G=sorted((r for r in G if r['group'] not in cal),key=lambda r:r['group']);print('texts over',END,':',n,'; not used for the constants:',len(G));G=[G[i] for i in sorted(np.random.default_rng(104).choice(len(G),NT,False))]
    def rows(r,sw,end,w0=False):
        p=len(r['prompt_ids']);assert p<min(sw);o=[]
        for a,s in [('E',None),('P',0)]+[('W0',0)]*w0+[(f'W{s}',s) for s in sw]:
            sc=[[1,['rsr']]] if a=='P' else [[1,['narrow']]] if a=='W0' else [[1,['exact']]]+([[s-p+1,['narrow']]] if s else [])
            o.append(dict(rid=f"{r['group']}_{a}",group=r['group'],prompt_ids=r['prompt_ids'],hist=r['gen'][:end-p+1],kind='Q',t_b=end-p+1,actions=[],after='forced',seed=r['seed'],n_end=end-p+1,klref=None,sched=sc,meta=dict(arm=a,s=s,task=r['meta']['task'],item=r['meta']['item'])))
        return o
    w=lambda n,R:(json.dump(dict(plan='HX1017',rows=R),open(SD+f'r104_{n}.json','w')),print(n,len(R),'rows'));g=next(r for r in G if len(r['prompt_ids'])<250);S=rows(g,(256,512,1024),1536,True);w('s',S);w('d',[dict(x,rid=x['rid']+'_d',sched=[[1,['rsr']]]) for x in S])
    for k in(0,1): w(k,[x for r in G[k::2] for x in rows(r,SW,END)])
    P=[len(r['prompt_ids']) for r in G];print('prompts',min(P),'to',max(P),'tokens; tasks',{t:sum(r['meta']['task']==t for r in G) for t in('math','struct')},'; still thinking at',END,':',sum(248069 not in r['gen'][:END-len(r['prompt_ids'])] for r in G),[r['group'] for r in G])
if sys.argv[1:]==['spec']: spec();sys.exit()
CPUT=sys.argv[1:]==['cpu']
if CPUT: sys.argv=sys.argv[:1];os.environ['E93_MF']='6'
import torch
os.environ.setdefault('E191_CMP','HX1017_u2')
D0=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[D0,os.path.join(D0,'..','..','E-0191','code')]
import sw194 as SWM   # its decode of stored codes (mat); its step and actions are not installed
import cmp191 as C,br190 as BN,br185 as BR,ls126,d170
QN=('qp','qps','qv','qvs')
class T: ref=None;num=None;o1={};err={};w0=[];rows=[];eng=None;kl=None;rd=None;pos=0
def step104(GS,s,j,qc,kc,vc,gc,bc,o,L,d,SS,l2,m,Hh,Hk,DK,DV,MM,NW,NWC,PER):
    """the deployed step, then the exact shadow of the codec rows on their idle FP32 slab, then the squared read errors of the step -> T.num [layer, row, 4]"""
    C.step_cmp(GS,s,j,qc,kc,vc,gc,bc,o,L,d,SS,l2,m,Hh,Hk,DK,DV,MM,NW,NWC,PER);on=d['mode']>=2
    if j not in T.o1: T.o1[j]=torch.zeros_like(o)
    L32,d32=ls126.lay32(L,d,m);GS.step(qc,kc,vc,gc,bc,T.o1[j],L32,d32,SS,L32.xcls,l2,m,Hh,Hk,DK,DV,MM,NW=NW,nw=NWC,per=None,mode=(~on).int(),msel=0,qsh=0)
    x,z=(y.view(m,-1).float() for y in(o,T.o1[j]));y=x[T.ref];q=lambda u:u.square().sum(-1);T.num[j].copy_(torch.stack([q(x-y),q(y),q(x-z)*on,torch.where(on,q(z),1.)],-1))
@torch.no_grad()
def narrow(ss,stA,r):
    """exact slab of row r -> codes of the plan at phase TT - 1, queue emptied, mode 1; the slab stays as the shadow. -> relative squared error [layers, H]"""
    t=int(d170.TT[r])-1;ia=torch.tensor([r],device=ss.dev);keep=dict(d170.CUR);E=[]
    for j in sorted(stA):
        d=stA[j];d170.CUR.update(layer=j,t=t)
        try: ls126._write(ss,{'S':{j:d}},[ia])
        finally: d170.CUR.update(keep)
        for n in QN: d[n][r].zero_()
        d['mode'][r]=1;X=d['f32'][r];E.append((SWM.mat(ss.lay[j],d,r,j,t)-X).square().sum((1,2))/X.square().sum((1,2)).clamp_min(1e-30))
    return torch.stack(E).cpu().numpy()
def exact(stA,r,ps=()):
    """row r goes on from its FP32 slab; rows ps (arm P) take it as the start of their shadow"""
    for d in stA.values():
        for n in QN: d[n][r].zero_()
        d['mode'][r]=0
        for p in ps: d['f32'][p].copy_(d['f32'][r])
def install(rows):
    inst0();ls126.step_ls=step104;ap0,b0=BR.apply185,BN.EI.build;ar=[x['meta']['arm'] for x in rows];ref=[next(i for i,y in enumerate(rows) if y['group']==x['group'] and ar[i]=='E') for x in rows]
    def apply(eng,sl,todo,rid2row,hook):
        stA=sl.state['S'];ss=eng.state_store
        for r,a in todo:
            assert len(a)==1 and a[0] in('exact','narrow','rsr'),a
            if a==['exact']: assert T.ex[r];exact(stA,r,[i for i in range(len(rows)) if ref[i]==r and ar[i]=='P'] if ar[r]=='E' else ())
        for r,a in todo:
            if a==['narrow']:
                assert int(d170.TT[r])==int(d170.TT[ref[r]]) and sl.lens[r]==max(rows[r]['meta']['s'],len(rows[r]['prompt_ids'])),(r,int(sl.lens[r]));old={(j,n):d[n][r].clone() for j,d in stA.items() for n in('codes','aux')} if ar[r]=='W0' else {}
                T.err[r]=e=narrow(ss,stA,r);T.w0+=[sum(int((stA[j][n][r]!=v).sum()) for (j,n),v in old.items())] if old else [];print(f'[r104] row {r} {rows[r]["rid"]}: narrowed after {int(sl.lens[r])} tokens, phase {int(d170.TT[r])-1}, relative squared error median {np.median(e):.5f} max {e.max():.5f}',flush=True)
        rs=[(r,['rsr']) for r,a in todo if a!=['exact']]
        if rs: ap0(eng,sl,rs,rid2row,hook)
    def build(*a,**k):
        eng,ctx=b0(*a,**k);T.eng=eng;dev=eng.dev;n=len(rows);T.ref=torch.tensor(ref,device=dev);T.num=torch.zeros(24,n,4,device=dev);T.ex=[x['sched'][0][1]==['exact'] for x in rows];c=[0];pf,st=eng.prefill,eng.step;end=max(len(x['prompt_ids'])+x['n_end']-1 for x in rows)
        T.kl=torch.full((n,end),float('nan'),device=dev);T.rd=torch.full((n,end,24,2),float('nan'),dtype=torch.float16,device=dev)
        def prefill(ids,*b,**q):
            r=c[0];c[0]+=1;assert list(ids)==rows[r]['prompt_ids'];BR.B.FP['on']=T.ex[r]
            try: out=pf(ids,*b,**q)
            finally: BR.B.FP['on']=False
            e=-(-len(ids)//128);want=1 if T.ex[r] else e;assert len(d170.TC)==24 and set(d170.TC.values())=={want},('encodes of the prompt',d170.TC,want);d170.TC.update({j:e for j in d170.TC});return out      # join copies TC into TT
        def step(sl,toks,m=None):
            live=[r for r in range(n) if sl.items[r] is not None];p=[int(sl.lens[r]) for r in live];lg=st(sl,toks,m);i,q=torch.tensor(live,device=dev),torch.tensor(p,device=dev);l=torch.log_softmax(lg.reshape(n,-1).float(),-1)
            kl=torch.cat([(y.exp()*(y-l[b:b+16].double())).sum(-1).float() for b in range(0,n,16) for y in(l[T.ref[b:b+16]].double(),)])
            T.kl[i,q]=kl[i];z=T.num;T.rd[i,q]=torch.stack([z[...,0]/z[...,1],z[...,2]/z[...,3]],-1).transpose(0,1)[i].half();return lg
        eng.prefill,eng.step=prefill,step;return eng,ctx
    BR.apply185,BN.EI.build=apply,build
def finish(out,rows):
    C.finish(out);g=T.eng.graph_info;ar=list(dict.fromkeys(x['meta']['arm'] for x in rows));m=len(ar);tx=[x['group'] for x in rows[::m]];assert [x['rid'] for x in rows]==[f'{t}_{a}' for t in tx for a in ar];f=lambda y:y.cpu().numpy().reshape(len(tx),m,*y.shape[1:]);kl,rd=f(T.kl),f(T.rd);pl=[len(x['prompt_ids']) for x in rows[::m]];s=[rows[i]['meta']['s'] or 0 for i in range(m)]
    np.savez_compressed(out+'.r104.npz',kl=kl,tot=rd[...,0],loc=rd[...,1],arms=ar,s=s,plen=pl,rids=tx,tasks=[x['meta']['task'] for x in rows[::m]],err=np.stack([T.err[r] for r in sorted(T.err)]).reshape(len(tx),-1,24,32),err_arms=[ar[r] for r in sorted(T.err) if r<m],bits=np.array([[int(b) for b in T.eng.state_store.lay[j].bits] for j in range(24)]))
    w=torch.stack([C.CS[j][1][...,0] for j in range(24)],1).cpu().numpy();P=np.nanmean(kl[:,ar.index('P')]);bad=[];print(f'[r104] texts {len(tx)}, positions to {kl.shape[-1]}; mean KL per arm',dict(zip(ar,np.nanmean(kl,(0,2)).round(5).tolist())),'graph',g,flush=True)
    if not('--no-graph' in sys.argv or(g['failed'] is None and g['replays']>0)): bad.append('graph')
    for i,x in enumerate(rows):
        a=x['meta']['arm'];p=len(x['prompt_ids']);n=0 if a=='E' else p+x['n_end']-1-max(s[i%m],p)
        if not (w[i]==n).all(): bad.append(('codec writes',x['rid'],n,w[i].min(),w[i].max()))
    for k,a in enumerate(ar):
        if a[0]=='W' and s[k]: v=np.nanmean(kl[:,k,:s[k]]);print(f'[r104] {a} before the switch: mean KL to E {v:.2e} (P {P:.2e}), largest read difference {np.nanmax(rd[:,k,:s[k],:,0]):.1e}',flush=True);bad+=[(a,'is not E before s')]*(not v<.01*P)
    if not np.nanmax(np.abs(kl[:,0]))==0: bad.append('KL of E')
    if 'W0' in ar: q=np.nanmean(np.abs(kl[:,ar.index('W0')]-kl[:,ar.index('P')]));print(f'[r104] W0: bytes that differ from the prefill\'s own codes {T.w0}; mean |KL W0 - KL P| {q:.2e}',flush=True);bad+=['W0 bytes']*any(T.w0)+['W0 is not P']*(not q<.01*P)
    print('[r104] '+('ALL CHECKS PASS' if not bad else f'FAIL (output written) {bad[:6]}'),flush=True);assert not bad
def main():
    arg=lambda n:sys.argv[sys.argv.index(n)+1];rows=json.load(open(arg('--spec')))['rows'];assert C.NAME=='HX1017_u2' and BN.EI.MF==len(rows),(C.NAME,BN.EI.MF)
    if '--stat-from' not in sys.argv: sys.argv+=['--stat-from','0']
    BN.install=lambda:install(rows);BN.main();finish(arg('--out'),rows)
inst0=BN.install
# ---------------------------------------------------------------- CPU test
def cpu():
    import trishim190 as TR,test190s1 as TS,fitref168,statecodecs as SC,state98f as SF,replay187 as RP,replay187d as RD,cmp191k,gdn126 as G
    torch.set_grad_enabled(False);dev=torch.device('cpu');K=V=128;f0=TR.fake
    def fake():      # = test194sw.py
        m=f0();tl=m['triton.language'];t=TR.T;tl.exp2=TR.f1(torch.exp2);tl.sqrt_rn=TR.f1(torch.sqrt);tl.broadcast_to=lambda x,s:t(x.t.expand(s),x.d);tl.extra.cuda=types.SimpleNamespace(libdevice=tl.extra.libdevice);m['triton'].next_power_of_2=lambda n:1<<(n-1).bit_length();return m
    TR.fake=fake;md=TR.load_mods(('gdn98k','gdn98x','gdn126s','gdn190r','cmp191k'));fitref168._RF=TR.load_mods(('statequant.kernels._stepquant_triton','ref163')).ref163;GS=md.gdn126s;C.K9=md.cmp191k;BN.G9=md.gdn190r
    fm=D0+'/mix70.py';src=open(fm).read();X=types.ModuleType('mix70_part');X.__file__=fm;exec(compile(src[:src.rindex('# ---------------------------------------------------------------- driver')],fm,'exec'),X.__dict__)   # its reference write
    pl=torch.load(os.environ['E168_PLAN'],map_location='cpu',weights_only=False)['plan'];H,Hk=8,4;j=max(sorted(pl),key=lambda j:len(set(np.asarray(pl[j][0])[:H].tolist())));bits=torch.as_tensor(np.asarray(pl[j][0]))[:H].clone();wt=torch.as_tensor(np.asarray(pl[j][1])).float()[:H].clone();N,sm=13,4;ar=['E','P','W0',f'W{sm}','Wend'];m=len(ar);sw={2:0,3:sm};t0=2
    L=G.Lay(bits,wt,dev);z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t);u8=torch.uint8;d=dict(codes=z(m,L.NB,t=u8),aux=z(m,L.NA,t=torch.float16),qp=z(m,8,H,K,t=u8),qps=z(m,8,H),qv=z(m,8,H,V,t=u8),qvs=z(m,8,H),f32=z(m,H,K,V),mode=torch.zeros(m,dtype=torch.int32));g=torch.Generator().manual_seed(0);S0=(torch.randn(H,K,6,generator=g)@torch.randn(H,6,V,generator=g))*.3+.2*torch.randn(H,K,V,generator=g)
    ss=types.SimpleNamespace(lay={j:L},dev=dev,base=types.SimpleNamespace(plan={j:(bits,wt)},_pd={},group=32));d['f32'][:]=S0;d170.TT=d170.SB=torch.full((m,),t0,dtype=torch.int32);d170.NLAY[0]=j+1;UT=torch.tensor(np.load(BN.TAB)['UT'])[:,j,:H].contiguous();C.CO={j:C.CO[j][:H]};BN.S.ut={j:UT};BN.S.st={j:z(m,H,3)};T.ref=torch.zeros(m,dtype=torch.long);T.num={j:z(m,4)}
    # P: the engine's own prompt-end path: base.quantize's fit at count t0 - 1, FastStore.join's packing
    d170.CUR.update(layer=j,t=t0-1);_,zz,rf,c,_=SC.fit_codes(S0[None],bits,wt,32,None);jn=SF.FastStore.join
    while jn.__closure__ and any(callable(q.cell_contents) for q in jn.__closure__): jn=next(q.cell_contents for q in jn.__closure__ if callable(q.cell_contents))
    st=dict(S=[d]);lay=types.SimpleNamespace(recurrent_states={0:S0[None]});jn(types.SimpleNamespace(eng_rec=[0],fast_kind='S2_GGA_PW',li_of=[0],prefill_pw={0:dict(O=S0[None])},pre_codes={0:(None,zz,rf,c,bits)},lay=[L],check=False),types.SimpleNamespace(state=st),1,types.SimpleNamespace(layers=[lay]));d['mode'][1]=2
    per=GS.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':',1)[0]))['auto_max']);SS=z(m,H,K,V);cod=RD.CodecD(dev);psi=cod.psi([(j,h) for h in range(H)],dev);f8=lambda n,s,r:(d[n][r].view(torch.float8_e4m3fn).float()*d[s][r][...,None]).transpose(0,1);Sx=S0.clone();raw=lambda t:t.contiguous().reshape(-1).view(u8)
    nd=nn=nf=0;pq=ro=xo=xs=wp=we=0.;co=torch.as_tensor(C.CO[j]);tm=[]
    for i in range(N):
        for r,s in sw.items():
            if i==s: e=narrow(ss,{j:d},r);d['mode'][r]=2;tm.append(round(float(np.median(e)),4))
        cod_rows=[r for r in range(m) if int(d['mode'][r])==2];tt=int(d170.TT[1]);old={r:(SWM.mat(L,d,r,j,tt-1),f8('qp','qps',r),f8('qv','qvs',r)) for r in cod_rows};inp=TS.inputs(m,H,Hk,dev,100+i)
        inp=tuple(y.view(m,-1,*y.shape[1:])[:1].expand(m,*[-1]*y.dim()).reshape(y.shape).contiguous() for y in inp);o=torch.zeros(m*H,V,dtype=torch.bfloat16);step104(GS,None,j,*inp,o,L,d,SS,True,m,H,Hk,K,V,8,4,{},per)
        l2=lambda y:RP.l2n(y.view(m,Hk,K)[0].float()).repeat_interleave(H//Hk,0);q,k,v,a,b=l2(inp[0])*K**-.5,l2(inp[1]),inp[2].view(m,H,V)[0].float(),inp[3].view(m,H)[0].float().exp(),inp[4].view(m,H)[0].float();Sx,_=RP.gdn(Sx,k,v,a,b);rd=lambda S:torch.einsum('hk,hkv->hv',q,S);O=o.view(m,H,V).float();rel=lambda x,y:float((x-y).abs().max()/y.abs().max())
        xo=max(xo,rel(O[0],rd(Sx)));xs=max(xs,rel(d['f32'][0],Sx),rel(d['f32'][1],Sx));assert int(d170.TT[0])==tt+1 and len(set(d170.TT.tolist()))==1
        for r in cod_rows[:1]+cod_rows[2:]:     # P and W_s against the plain torch reference of the deployed write, started from the stored state
            M0,P,Q=old[r];R=lambda cd:X.ref_write(M0,P,Q,k,v,a,b,bits,wt,torch.full((H,),tt),psi,UT[0][...,:8],co,torch.zeros(H,3),torch.ones(H),C.KAP,C.TAU,cd);y=R(cod);_,rk,ck=(torch.stack(u) for u in zip(*(TS.unpack(L,d,r,h) for h in range(H))));eq=(rk==y[4][0]).flatten(1).all(1)&(ck.expand_as(rk)==y[4][1].expand_as(rk)).flatten(1).all(1);nf+=int((~eq).sum())
            if not bool(eq.all()): y=R(X.Stored(cod,rk,ck))
            now=SWM.mat(L,d,r,j,tt);e=(now-y[0]).abs()/y[0].abs().amax((1,2),keepdim=True);nd+=int((e>1e-5).sum());nn+=e.numel();pq=max(pq,rel(f8('qp','qps',r),y[1]),rel(f8('qv','qvs',r),y[2]))
            bk=b[:,None]*k;om=y[3]+torch.einsum('hmk,hmv->hkv',y[1][:,:-1],y[2][:,:-1])+bk[:,:,None]*v[:,None];ro=max(ro,rel(O[r],rd(om)));num=T.num[j][r];ex=float((O[r]-O[0]).square().sum()/O[0].square().sum());assert abs(float(num[0]/num[1])/ex-1)<1e-4 and abs(float(num[2]/num[3])/ex-1)<1e-4,(r,num,ex)
        same=lambda r,u:sum(int((raw(d[n][r])!=raw(d[n][u])).sum()) for n in('codes','aux',*QN))+int((O[r]!=O[u]).sum());wp+=same(2,1);we+=int((d['f32'][4]!=d['f32'][0]).sum())+int((O[4]!=O[0]).sum())+(int((O[3]!=O[0]).sum()) if i<sm else 0)
    cw=C.CS[j][1][...,0];print(f'[cpu] layer {j}, widths {bits.tolist()}, HX1017_u2, {N} writes, counts {t0} to {t0+N-1}; conversion error W0, W{sm} (median) {tm}')
    print(f'[cpu] P and W{sm} against the torch reference of the deployed write (scales, phase, compensation, guard, RSR, FP8 queue): elements off by more than 1e-5 {nd} of {nn}; queue within {pq:.1e}; read within {ro:.1e} (bf16 {2**-8:.1e}); own fit gave other scales in {nf} head-writes')
    print(f'[cpu] W0 against P: {wp:.0f} stored bytes or read values differ; W{sm} before s and Wend against E: {we:.0f}; E against the exact recursion: state {xs:.1e}, read {xo:.1e}; codec writes per row {cw[:,0].tolist()}')
    assert nd<=1e-4*nn and pq<2e-6 and ro<2**-7 and wp==we==0 and xs<1e-5 and xo<2**-7 and (cw==torch.tensor([0,N,N,N-sm,0])[:,None]).all();print('[cpu] ALL PASS')
def glue():
    """install, prefill bookkeeping, actions at the right token, KL / read store and finish on specs/r104_s.json; real: every action, the conversion of all 24 layers, finish; stubs: model, prefill, layer steps, br185's loop"""
    import tempfile,statecodecs as SC,gdn126 as G,packed98 as PK
    torch.set_grad_enabled(False);dev=torch.device('cpu');rows=json.load(open(SD+'r104_s.json'))['rows'];n=len(rows);pl=torch.load(os.environ['E168_PLAN'],map_location='cpu',weights_only=False)['plan'];pl={j:(torch.as_tensor(np.asarray(pl[j][0])),torch.as_tensor(np.asarray(pl[j][1])).float()) for j in pl};z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t);u8=torch.uint8
    lay={j:G.Lay(*pl[j],dev) for j in range(24)};st={j:dict(codes=z(n,L.NB,t=u8),aux=z(n,L.NA,t=torch.float16),qp=z(n,8,32,128,t=u8),qps=z(n,8,32),qv=z(n,8,32,128,t=u8),qvs=z(n,8,32),f32=z(n,32,128,128),mode=torch.ones(n,dtype=torch.int32)) for j,L in lay.items()};ss=types.SimpleNamespace(lay=[lay[j] for j in range(24)],dev=dev,base=types.SimpleNamespace(plan=pl,_pd={},group=32))
    d170.TT=d170.SB=z(n,t=torch.int32);C.CS.clear();T.o1.clear();C.CO=np.load(C.coef_path(C.NAME))['ah'][...,None].repeat(3,-1);sl=types.SimpleNamespace(state={'S':st},items=[None]*n,lens=[0]*n);torch.cuda.synchronize=lambda *a:None;g=torch.Generator().manual_seed(0);X={j:torch.randn(32,128,128,generator=g) for j in lay};nop=types.SimpleNamespace(step=lambda *a,**k:None)
    def pf(ids):
        L=len(ids);d170.TC.clear();e=1 if BR.B.FP['on'] else -(-L//128);d170.TC.update({j:e for j in range(24)});return None,None
    def cmpstub(GS,s,j,*a):
        o=a[5];md=a[7]['mode'];C.CS.setdefault(j,(None,z(n,32,5)))[1][md>=2,:,0]+=1;o.copy_((1+.1*(md>=2).float()).repeat_interleave(32)[:,None].expand_as(o))
        if j==23: d170.TT.add_(1)
    def st0(sl_,toks,m=None):
        for j in range(24): ls126.step_ls(nop,None,j,*[None]*5,torch.zeros(n*32,128),lay[j],st[j],None,True,n,32,16,128,128,8,4,{},{})
        for r in range(n): sl.lens[r]+=sl.items[r] is not None
        b=torch.randn(1,50,generator=g);return b+.2*(st[0]['mode']>=2).float()[:,None]*torch.arange(50)/50
    eng=types.SimpleNamespace(state_store=ss,dev=dev,prefill=pf,step=st0,graph_info=dict(failed=None,replays=1));BN.EI.build=lambda *a,**k:(eng,None);C.step_cmp=cmpstub;ls126.lay32=lambda L,d,m:(types.SimpleNamespace(xcls=None),d)
    def loop():
        e,_=BN.EI.build()
        for r,x in enumerate(rows):
            e.prefill(list(x['prompt_ids']));d170.TT[r]=d170.TC[0];sl.lens[r]=len(x['prompt_ids']);sl.items[r]=dict(x=x,_gen=[x['hist'][0]])
            for j in range(24): st[j]['f32'][r]=X[j]; d170.CUR.update(layer=j,t=int(d170.TT[r])-1);ls126._write(ss,{'S':{j:st[j]}},[torch.tensor([r])])
        while any(sl.items):
            td=[(r,a) for r,it in enumerate(sl.items) if it for t,a in it['x']['sched'] if t==len(it['_gen'])]
            if td: BR.apply185(e,sl,td,None,None)
            e.step(sl,None,n)
            for r,it in enumerate(sl.items):
                if it: it['_gen'].append(it['x']['hist'][len(it['_gen'])]); sl.items[r]=it if len(it['_gen'])<it['x']['n_end'] else None
    out=tempfile.mkdtemp()+'/o';BR.main=loop;sys.argv+=['--spec',SD+'r104_s.json','--out',out];main();q=np.load(out+'.r104.npz');k=q['kl'];p=int(q['plen'][0])
    for i,a in enumerate(q['arms']):
        on=np.nonzero(k[0,i]>1e-9)[0];want=None if a=='E' else max(p,int(q['s'][i]));assert (on.min() if len(on) else None)==want and np.isnan(k[0,i,:p]).all() and np.isfinite(k[0,i,p:]).all() and k.shape[-1]==1536,(a,want,on[:3])
        if want: assert abs(float(q['tot'][0,i,want,5])-.01)<1e-3 and q['tot'][0,i,want-1 if want>p else want,5]==(0 if want>p else q['tot'][0,i,want,5])
    print('[cpu] glue: first position with an error per arm = its s, prompt',p,'tokens; codec writes, phases and schedule as asked: PASS')
if __name__=='__main__': (cpu(),glue()) if CPUT else main()
