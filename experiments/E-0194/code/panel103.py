"""panel103.py (step 103, the joint panel): teacher-forced damage of JOINT narrowings on the 32 texts of step 104. Driver = E-0191 cmp191.py on br185.py (deployed engine with compensation) + replay104.py's conversion (imported, nothing edited).
One batch = ONE state plan and its constants (engine-wide). Rows, in this order: E per text (exact FP32 state, KV 3 bit: the KL reference, in the same batch), F per text (FP16 state = every write rounded as E-0193 brj193.py, KV 3 bit, never narrowed), then lanes: one per text and KV choice.
A lane at EVERY s of the spec: right after the step that makes s tokens cached and before the engine packs, the lane becomes a copy of its text's F row (state, convolution, KV arena, exact window, layout), then at once
  state: FP16 matrix -> the plan's codes (replay104.narrow: the prefill's fit at the phase of the next step, queue empty), then the deployed write with compensation and RSR
  KV: every chosen unit (attention layer x K or V) 3 -> 2 bit: stored blocks by brk193s.conv 'gain', the block completed at s and later ones written once at 2 bit from the exact window; the other role of the layer is not touched (byte check)
Token s (counted from 0) is the first one read under the new widths; damage = KL(E || lane) at tokens s .. s + hor - 1; at s + hor the lane is taken again. So a lane at s is what a row of its own would be ('null' lanes = no change at all; FP32 state until the first s, so that they differ from F there, and must equal F bit for bit from it on: the copy is complete).
meta.kv: units as [[layer 0-7, 'K' | 'V'], ..]; meta.lane name; meta.null 1 = no KV and no state change.
OUT.n103.npz: dam [text, lane, s, 1 + windows] mean KL (all, then windows 0-64, 64-256, 256-1,024, 1,024-2,048), fp the same for F, kl [row, token] f32, bits [24, 32], err [conversion of the state: lane row, s, 24, 32], kv check.
P103_ATT=1 with --no-graph: after the first s the attention output of every row and layer against a dense softmax over the values read back from the arena (are K and V really read at their own widths).
usage: panel103.py --spec S --out O  |  panel103.py cpu103"""
import os,sys,json,types,numpy as np
CPUT=sys.argv[1:]==['cpu103']
if CPUT: sys.argv=sys.argv[:1];os.environ['E93_MF']='18'
os.environ['E193_UNTIL']='[128,128,128,128,128,128,128,128]';os.environ['E193_RQ']='gain'      # only to import brk193s for conv
D0=os.path.dirname(os.path.abspath(__file__));sys.path[:]=[p for p in sys.path if os.path.abspath(p or '.')!=D0]
import torch
import score98 as S8
assert hasattr(S8,'stage_of'),S8.__file__
sys.path+=[D0,os.path.join(D0,'..','..','E-0193','code')]
import replay104 as R
import engine98f as EF
PK0=EF.EngineF._pack_rows      # the engine's own packing, before brk193s wraps it
import brk193s as KS,packed98 as P,gen98 as G98
G98.kv_specs=KS.B.k0;S8._fqK,S8._fqV=KS.k0,KS.v0
C,BN,BR,T,d170=R.C,R.BN,R.BR,R.T,R.d170
class N: rows=[];s=[];hor=0;nt=0;ref=None;kl=None;err={};kv=[];bad=[];hmax=0.;nst=0;att=[];sl=None;lanes=[]
def windows(h): return [(0,h)]+[(a,min(b,h)) for a,b in((0,64),(64,256),(256,1024),(1024,2048)) if a<h]
def fork(s,sl,f,r):
    """row r := row f, everything a later step reads"""
    S=sl.state['S']
    for d in S.values():
        for n,t in d.items():
            if n!='mode' and torch.is_tensor(t) and t.dim() and t.shape[0]==EF.MF: t[r].copy_(t[f])
        d['mode'][r]=0
    for i,L in enumerate(sl.cache.layers):
        for n in('ak','av','wk','wv'):
            t=getattr(L,n,None)
            if t is not None: t[r].copy_(t[f])
        c=getattr(L,'conv_states',None)
        if isinstance(c,dict):
            for t in c.values():
                if torch.is_tensor(t): assert t.shape[0]==EF.MF,t.shape;t[r].copy_(t[f])
    sl.rows[r]={i:[list(x[0]),list(x[1]),x[2]] for i,x in sl.rows[f].items()};assert sl.done[r]==sl.done[f] and int(sl.lens[r])==int(sl.lens[f]) and int(d170.TT[r])==int(d170.TT[f]) and sl.items[r]['next']==sl.items[f]['next'],('rows of one text out of step',r,f)
def narrow_kv(s,sl,r,units):
    """units {layer index: roles} of row r 3 -> 2 bit; the stored part [0, done) only. -> relative distances of what is read back to conv()"""
    n=sl.done.get(r,0);o=[]
    for q,ro in units.items():
        i=s.att[q];L=sl.cache.layers[i];(st,),un,cur=sl.rows[r][i];wk,wv,Tc=st;assert (wk,wv)==(3,3) and not un and cur==0;keep={x:(L.ak if x=='K' else L.av)[r].clone() for x in 'KV' if x not in ro}
        for x in ro:
            y=KS.conv(L.get(r,x,3,Tc,n),-2 if x=='K' else -1) if n else None;(L.ak if x=='K' else L.av)[r].zero_()
            if n: L.put_all(r,x,2,Tc,y);z=L.get(r,x,2,Tc,n).float();o.append(float((z-y.float()).norm()/y.float().norm()))
        assert all(torch.equal((L.ak if x=='K' else L.av)[r],v) for x,v in keep.items()),('the other role changed',r,q);sl.rows[r][i]=[[(2 if 'K' in ro else 3,2 if 'V' in ro else 3,Tc)],[],0]
    sl.set_meta(r);return o
def install(S):
    rows=S['rows'];N.rows,N.s,N.hor=rows,S['s'],S['hor'];n=len(rows);R.inst0();R.ls126.step_ls=C.step_cmp;ap0,b0=BR.apply185,BN.EI.build;nm=[x['meta']['lane'] for x in rows];tx=list(dict.fromkeys(x['group'] for x in rows));N.nt=m=len(tx);ti=[tx.index(x['group']) for x in rows]
    assert nm[:2*m]==['E']*m+['F']*m and ti[:2*m]==[*range(m)]*2 and 'E' not in nm[2*m:] and 'F' not in nm[2*m:];un=[{} for _ in rows]
    for u,x in zip(un,rows):
        for q,ro in x['meta']['kv']: assert ro not in u.get(q,'') and 0<=q<8;u[q]=u.get(q,'')+ro
    nul=[bool(x['meta'].get('null')) for x in rows];h=2*m+sum(nul);assert all(nul[2*m:h]) and not any(nul[h:]) and not any(u for u,z in zip(un,nul) if z),'null lanes come first'
    assert all(a%128==0 and b-a>=N.hor for a,b in zip(N.s,[*N.s[1:],1<<40])) and N.s[-1]+N.hor==S['end'] and all(len(x['prompt_ids'])+x['n_end']-1==S['end'] and len(x['prompt_ids'])<=N.s[0]-256 and len(x['hist'])==x['n_end'] for x in rows) and all(x['hist']==rows[ti[r]]['hist'] and x['prompt_ids']==rows[ti[r]]['prompt_ids'] for r,x in enumerate(rows));T.ex=[True]*n;N.units=un
    def apply(eng,sl,todo,rid2row,hook):
        for r,a in todo: assert a==['exact'] and len(sl.items[r]['_gen'])==1,(r,a);R.exact(sl.state['S'],r)
    def pack(s,sl):
        live=[r for r in range(n) if sl.items[r] is not None];now=[r for r in live if r>=2*m and int(sl.lens[r]) in N.s]
        for r in now:
            fork(s,sl,m+ti[r],r);N.kv+=narrow_kv(s,sl,r,un[r])
            if not un[r]: sl.set_meta(r)
        PK0(s,sl);go=[r for r in now if not nul[r]]
        for r in go:
            for d in sl.state['S'].values(): d['f32'][r]=d['f32'][r].half().float()
            p=int(sl.lens[r]);t=int(d170.TT[r]);N.err[r,p]=e=R.narrow(s.state_store,sl.state['S'],r);assert int(d170.TT[r])==t
            if r==go[0] or n<=16: print(f'[n103] row {r} {rows[r]["rid"]}: taken from F at {p} cached tokens, state -> plan at phase {t-1}, relative squared error median {np.median(e):.5f} max {e.max():.5f}; K, V bits by layer {[tuple(sl.rows[r][i][0][0][:2]) for i in s.att]}',flush=True)
        if go:
            import io,contextlib
            with contextlib.redirect_stdout(io.StringIO()): ap0(s,sl,[(r,['rsr']) for r in go],None,None)
        for r in now:
            want=[(2 if 'K' in un[r].get(q,'') else 3,2 if 'V' in un[r].get(q,'') else 3) for q in range(8)];got=[tuple(int(v) for v in sl.meta_h[q,r][:2]) for q in range(8)]
            if want!=got or any(int(d['mode'][r])!=(0 if nul[r] else 2) for d in sl.state['S'].values()): N.bad.append(('widths or mode after the switch',r,want,got))
            N.nsw[r]+=1
    def build(*a,**k):
        eng,ctx=b0(*a,**k);T.eng=eng;dev=eng.dev;assert len(eng.att)==8;N.ref=torch.tensor(ti,device=dev);N.kl=torch.full((n,S['end']),float('nan'),device=dev);N.nsw=[0]*n;c=[0];pf,st,at0=eng.prefill,eng.step,eng.attend
        def prefill(ids,*b,**q):
            r=c[0];c[0]+=1;assert list(ids)==rows[r]['prompt_ids'];BR.B.FP['on']=True
            try: out=pf(ids,*b,**q)
            finally: BR.B.FP['on']=False
            assert len(d170.TC)==24 and set(d170.TC.values())=={1},d170.TC;d170.TC.update({j:-(-len(ids)//128) for j in d170.TC});return out
        def step(sl,toks,m_=None):
            N.sl=sl;live=[r for r in range(n) if sl.items[r] is not None];nu=[q for q in range(2*m,h) if N.nsw[q]]      # texts end at different steps; a null lane is FP32 until it is first taken from F, so an incomplete copy shows
            for d in sl.state['S'].values():      # what rows F read is an FP16 state
                x=d['f32'][m:2*m];y=x.half();x.copy_(y)
                for q in nu: d['f32'][q].copy_(d['f32'][q].half())
                if N.nst%512==0: N.hmax=torch.maximum(torch.as_tensor(N.hmax,device=dev),y.abs().max().float())
            N.nst+=1;i_=torch.tensor(live,device=dev);p=torch.tensor([int(sl.lens[r]) for r in live],device=dev);lg=st(sl,toks,m_);l=torch.log_softmax(lg.reshape(n,-1).float(),-1);N.kl[i_,p]=torch.cat([(y.exp()*(y-l[b:b+16].double())).sum(-1).float() for b in range(0,n,16) for y in(l[N.ref[b:b+16]].double(),)])[i_];return lg
        def attend(module,q,k,v,scaling):
            o=at0(module,q,k,v,scaling);i=module.layer_idx;V=s_=eng._cur_slice;L=V.cache.layers[i];H=EF.HP.hadamard(q.shape[-1],q.device);qr=q[:,:,0].float()@H
            if int(V.lens_dev[0])<N.s[0]: return o
            for r in range(n):
                (st_,),_,_=N.sl.rows[r][i];d=int(V.done_dev[r]);e=int(V.lens_dev[r]);j=torch.arange(d,e+1,device=q.device)%EF.W;K=torch.cat([L.get(r,'K',st_[0],st_[2],d).float(),L.wk[r][:,j].float()],1);W=torch.cat([L.get(r,'V',st_[1],st_[2],d).float(),L.wv[r][:,j].float()],1);x=qr[r].view(K.shape[0],-1,K.shape[-1]);y=(torch.softmax(x@K.transpose(1,2)*scaling,-1)@W).reshape(-1,K.shape[-1])@H.t();z=o[r,0].float().reshape(y.shape);N.att.append((r,eng.att.index(i),float((z-y).norm()/y.norm())))
            return o
        eng.prefill,eng.step=prefill,step
        if os.environ.get('P103_ATT')=='1': assert '--no-graph' in sys.argv;eng.attend=attend
        return eng,ctx
    BR.apply185,BN.EI.build,EF.EngineF._pack_rows=apply,build,pack
def finish(out,S):
    C.finish(out);rows=N.rows;n=len(rows);m=N.nt;bad=N.bad;g=T.eng.graph_info;kl=N.kl.cpu().numpy();nm=[x['meta']['lane'] for x in rows];ln=list(dict.fromkeys(nm[2*m:]));tx=[x['group'] for x in rows[:m]];ti=[tx.index(x['group']) for x in rows];W=windows(N.hor);p=[len(x['prompt_ids']) for x in rows];me=lambda r:np.array([[kl[r,s+a:s+b].mean(dtype=np.float64) for a,b in W] for s in N.s])
    dam=np.full((m,len(ln),len(N.s),len(W)),np.nan);fp=np.stack([me(m+t) for t in range(m)])
    for r in range(2*m,n): dam[ti[r],ln.index(nm[r])]=me(r)
    if '--no-graph' not in sys.argv and not(g['failed'] is None and g['replays']>0): bad.append(('graph',g))
    if not np.isfinite(dam).all() or not all(np.isfinite(kl[r,p[r]:]).all() and np.isnan(kl[r,:p[r]]).all() for r in range(n)): bad.append('missing positions')
    if np.nanmax(np.abs(kl[:m]))!=0: bad.append('KL of E')
    w=torch.stack([C.CS[q][1][...,0] for q in range(24)],1).cpu().numpy();nz=[]
    for r in range(n):
        z=r<2*m or bool(rows[r]['meta'].get('null'));want=0 if z else S['end']-N.s[0] if N.hor==(N.s[1]-N.s[0] if len(N.s)>1 else N.hor) else None
        if want is not None and not (w[r]==want).all(): bad.append(('codec writes',rows[r]['rid'],want,w[r].min(),w[r].max()))
        if N.nsw[r]!=(0 if r<2*m else len(N.s)): bad.append(('switches',rows[r]['rid'],N.nsw[r]))
        if r>=2*m and z: nz.append(float(np.abs(kl[r,N.s[0]:]-kl[m+ti[r],N.s[0]:]).max()))
    if nz: print(f'[n103] null lanes (no change) against F: largest KL difference {max(nz):.1e}',flush=True);bad+=['null lane is not F']*(max(nz)!=0);x=max(float(np.abs(kl[r,p[r]:N.s[0]]-kl[m+ti[r],p[r]:N.s[0]]).max()) for r in range(2*m,n) if rows[r]['meta'].get('null'));print(f'[n103] before the first s they differ by up to {x:.1e} (0 would make the check empty)',flush=True);bad+=['null check is empty']*(x==0)
    if N.kv and max(N.kv)>=.02: bad.append(('KV arena',max(N.kv)))
    if not np.isfinite(float(N.hmax)): bad.append('FP16 overflow')
    if N.att: a=np.array(N.att);x={nm[r]:round(float(a[a[:,0]==r][:,2].max()),5) for r in range(n)};print(f'[n103] attention output against a dense softmax over the stored values, {len(a)} row-layer-steps, largest relative distance by lane {x}',flush=True);bad+=[('attention',x)]*(not a[:,2].max()<.01)
    k=max(KS.N['n'],1);e=np.stack([N.err[q] for q in sorted(N.err)]) if N.err else np.zeros(0);tmp=out+'.n103.tmp.npz';np.savez_compressed(tmp,dam=dam,fp=fp,kl=kl.astype(np.float32),lanes=ln,texts=tx,s=N.s,hor=N.hor,windows=W,plan=S['plan'],cmp=S['cmp'],rids=[x['rid'] for x in rows],units=[json.dumps(next(x['meta']['kv'] for x in rows if x['meta']['lane']==l)) for l in ln],plen=p[:m],bits=np.array([[int(b) for b in T.eng.state_store.lay[j].bits] for j in range(24)]),err=e,err_keys=np.array(sorted(N.err)).reshape(-1,2),kv_check=np.array(N.kv),ok=not bad)
    print(f'[n103] plan {S["plan"]}, {m} texts x {len(ln)} lanes x {len(N.s)} switch times; KV conversions {len(N.kv)}, stored against converted values at most {max(N.kv,default=0):.1e}, slope of stored values {KS.N["sl0"]/k:.3f} -> {KS.N["sl1"]/k:.3f}; state conversions {len(N.err)}; largest |state| in FP16 {float(N.hmax):.1f}; graph {g}',flush=True);print('[n103] '+('ALL CHECKS PASS' if not bad else f'FAIL, {len(bad)}: {bad[:6]}'),flush=True)
    if bad: sys.exit(1)
    os.replace(tmp,out+'.n103.npz')
def main():
    arg=lambda n:sys.argv[sys.argv.index(n)+1];S=json.load(open(arg('--spec')));assert BN.EI.MF==len(S['rows']) and os.path.basename(os.environ['E168_PLAN'])==S['plan']+'.pt' and C.NAME==S['cmp'],(BN.EI.MF,os.environ['E168_PLAN'],C.NAME,S['plan'],S['cmp'])
    BN.install=lambda:install(S);BN.main();finish(arg('--out'),S)
# ---------------------------------------------------------------- CPU test: everything but the model, the layer kernels and the packed attention kernel (GPU smoke)
def cpu():
    import tempfile,gdn126 as G,trishim190 as TR,fitref168
    torch.set_grad_enabled(False);f0=TR.fake
    def fake():      # = replay104.cpu
        m=f0();tl=m['triton.language'];t=TR.T;tl.exp2=TR.f1(torch.exp2);tl.sqrt_rn=TR.f1(torch.sqrt);tl.broadcast_to=lambda x,s:t(x.t.expand(s),x.d);tl.extra.cuda=types.SimpleNamespace(libdevice=tl.extra.libdevice);m['triton'].next_power_of_2=lambda n:1<<(n-1).bit_length();return m
    TR.fake=fake;fitref168._RF=TR.load_mods(('statequant.kernels._stepquant_triton','ref163')).ref163;cp=torch.device('cpu');S=json.load(open(R.SD+'n103_s.json'));rows=[x for x in S['rows'] if x['group']==S['rows'][0]['group']];assert len(rows)==9;z2=[dict(x,group='t2',rid='t2_'+x['meta']['lane'],prompt_ids=x['prompt_ids']+x['hist'][:40],hist=x['hist'][40:]) for x in rows];rows=S['rows']=[y for x in zip(rows,z2) for y in x];n=len(rows);S.update(s=[384,768],hor=384,end=1152);PL_=[len(x['prompt_ids']) for x in rows]
    for x in rows: x['n_end']=1152-len(x['prompt_ids'])+1;x['hist']=x['hist'][:x['n_end']];x['t_b']=x['n_end']
    tmp=tempfile.mkdtemp();json.dump(S,open(tmp+'/s.json','w'));pl=torch.load(os.environ['E168_PLAN'],map_location='cpu',weights_only=False)['plan'];pl={q:(torch.as_tensor(np.asarray(pl[q][0])),torch.as_tensor(np.asarray(pl[q][1])).float()) for q in pl};z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t);u8=torch.uint8
    lay={q:G.Lay(*pl[q],cp) for q in range(24)};st={q:dict(codes=z(n,L.NB,t=u8),aux=z(n,L.NA,t=torch.float16),qp=z(n,8,32,128,t=u8),qps=z(n,8,32),qv=z(n,8,32,128,t=u8),qvs=z(n,8,32),f32=z(n,32,128,128),mode=torch.ones(n,dtype=torch.int32)) for q,L in lay.items()};ss=types.SimpleNamespace(lay=lay,dev=cp,base=types.SimpleNamespace(plan=pl,_pd={},group=32))
    d170.TT=d170.SB=z(n,t=torch.int32);C.CS.clear();torch.cuda.synchronize=lambda *a:None;g=torch.Generator().manual_seed(0);Tc=1152;att=list(range(3,32,4));e0=types.SimpleNamespace(probe={i:dict(kind='static',bk=3,bv=3) for i in att},nkv=4,hd=256,dev=cp,capture=None);X=torch.randn(997,4,256,generator=g).mul(torch.rand(1,1,256,generator=g)+.2).to(torch.bfloat16)
    lys=[P.ArenaLayer(e0,i,Tc) if i in att else types.SimpleNamespace(conv_states={0:z(n,8)}) for i in range(32)];sl=types.SimpleNamespace(state={'S':st},items=[None]*n,lens=torch.zeros(n,dtype=torch.long),done={},rows=[None]*n,cache=types.SimpleNamespace(layers=lys),meta_h=z(8,n,3,t=torch.int32),e=types.SimpleNamespace(att=att));sl.set_meta=lambda r:EF.SliceF.set_meta(sl,r)
    def pf(ids): assert BR.B.FP['on'];d170.TC.clear();d170.TC.update({q:1 for q in range(24)})
    log={}
    def cmpstub(GS,s,q,*a):      # a "write" of token t: state x .999 + something of the token; codec rows only counted; convolution state = the last token
        d=a[7];md=d['mode'];C.CS.setdefault(q,(None,z(n,32,5)))[1][md>=2,:,0]+=1;f=d['f32'];cv=lys[0].conv_states[0]
        for r in range(n):
            t=int(sl.lens[r])
            if sl.items[r] is None: continue
            if q==5: log[r,t]=(f[r].half().float()==f[r]).all().item()
            if md[r]==0: f[r]=f[r]*.999+.001*float(X[t%997,0,0])
            if q==0: cv[r]=cv[r]*.9+t+(7. if md[r]>=2 else 0.)
        if q==23: d170.TT.add_(1)
    class Eng:
        _target=staticmethod(lambda n:(n-128)//128*128 if n>128 else 0)
        def attend(s,*a): raise 0
        def step(s,sl_,toks,m=None):
            for q in range(24): R.ls126.step_ls(None,None,q,*[None]*6,lay[q],st[q],None,True,n,32,16,128,128,8,4,{},{})
            for i in att:
                for r in range(n): t=int(sl_.lens[r]);lys[i].wk[r][:,t%256]=X[(t*7+i)%997];lys[i].wv[r][:,t%256]=X[(t*3+i)%991]
            # "logits": depend on state, mode and everything stored, so a wrong copy shows
            lg=lambda r:(float(st[3]['f32'][r].double().sum())*1e-3 if st[3]['mode'][r]==0 else .3)+float(lys[0].conv_states[0][r,0])*1e-4+sum(float(lys[i].get(r,x,sl_.rows[r][i][0][0][x=='V'],Tc,sl_.done.get(r,0)).float().square().sum()) for i in att[::3] for x in 'KV')*1e-6
            b=torch.stack([torch.linspace(0,1,40)*(lg(r) if sl_.items[r] is not None and (int(sl_.lens[r])%16==0 or int(sl_.lens[r])%384 in(383,0,1)) else 0.) for r in range(n)])
            for r in range(n): sl_.lens[r]+=sl_.items[r] is not None
            EF.EngineF._pack_rows(s,sl_);return b
    eng=Eng();vars(eng).update(state_store=ss,dev=cp,prefill=pf,att=att,nkv=4,hd=256,graph_info=dict(failed=None,replays=1));global PK0;pk=PK0;import pack126 as PA;PA.FL=False;torch.Tensor.pin_memory=lambda s:s
    BN.EI.build=lambda *a,**k:(eng,None);C.step_cmp=cmpstub;snap={};CV={}
    def pack_probe(s,sl_):
        pk(s,sl_)
        for r in range(n):
            t=int(sl_.lens[r])
            if sl_.items[r] is not None and t in S['s']+[S['end']-1]:
                snap[t,r]=[[lys[i].get(r,x,sl_.rows[r][i][0][0][x=='V'],Tc,sl_.done[r]).clone() for x in 'KV'] for i in att]
                if r>=4 and t in S['s']: f=2+r%2;assert torch.equal(lys[0].conv_states[0][r],lys[0].conv_states[0][f]) and torch.equal(lys[3].wk[r],lys[3].wk[f]) and (t==384 or r<6 or CV[r]!=CV[f]),'copy'
            if sl_.items[r] is not None and t==767: CV[r]=float(lys[0].conv_states[0][r,0])
    PK0=pack_probe
    def loop():
        e,_=BN.EI.build()
        for r,x in enumerate(rows):
            L=len(x['prompt_ids']);e.prefill(list(x['prompt_ids']));t=e._target(L);assert t==0,L;sl.rows[r]={i:[*P.stages_of(e0.probe[i] if i in e0.probe else e0.probe[att[0]],Tc),0] for i in att};d170.TT[r]=d170.TC[0];sl.lens[r]=L;sl.done[r]=0;sl.items[r]=dict(x=x,_gen=[0],next=0);sl.set_meta(r)
            for q in range(24): st[q]['f32'][r]=torch.randn(32,128,128,generator=torch.Generator().manual_seed(q))
        while any(sl.items):
            td=[(r,a) for r,it in enumerate(sl.items) if it for t,a in it['x']['sched'] if t==len(it['_gen'])]
            if td: BR.apply185(e,sl,td,None,None)
            e.step(sl,None,n)
            for r,it in enumerate(sl.items):
                if it: it['_gen'].append(0); sl.items[r]=it if len(it['_gen'])<it['x']['n_end'] else None
    BR.main=loop;BR.EF.MF=n;P.MF=n;EF.MF=n;sys.argv+=['--spec',tmp+'/s.json','--out',tmp+'/o'];main();q=np.load(tmp+'/o.n103.npz');ln=q['lanes'].tolist();assert ln==['null','none','all','L1-4','L5-8','K','V'],ln
    assert all(log[2+r%2,t] and (log[4+r%2,t]==(t>=384)) for r,t in log if r<2) and not log[0,300] and len({t for r,t in log if r==0})==1152-57 and len({t for r,t in log if r==1})==1152-97,'FP16 of F, of null from the first s, FP32 of E'
    # stored values of every lane after the switch and at the end against conv() of what F had stored + one rounding of the exact values
    raw=lambda i,x,a,b:torch.stack([X[(t*(7 if x==0 else 3)+i)%(997 if x==0 else 991)] for t in range(a,b)],1);from_=lambda y,x,w:(KS.k0 if x==0 else KS.v0)(y,w);w=0.;c=0
    # tokens of the prompt were never written to the window by the stub: zeros
    def exact(i,x,a,b): y=raw(i,x,a,b);y[:,[t-a for t in range(a,min(b,PL_[r]))]]=0;return y
    for s in S['s']:
        for r in range(n):
            for k,i in enumerate(att):
                for x in(0,1):
                    two=(k,'KV'[x]) in [tuple(u) for u in rows[r]['meta']['kv']];d=s-256;o3=from_(exact(i,x,0,d),x,3);want=lambda e:torch.cat([KS.conv(o3,-2 if x==0 else -1) if two else o3,from_(exact(i,x,d,e),x,2 if two else 3)],1).float();ends=[(s,s-128)]+([(1151,896)] if s==768 else [])
                    for t,e in ends: got=snap[t,r][k][x].float();y=want(got.shape[1]);w=max(w,float((got-y).norm()/y.norm()));c+=1
    print(f'[cpu] stored K and V of every lane and layer after both switches and at the end, against conv() of F\'s stored part + one rounding from the exact window: {c} arrays, largest relative distance {w:.1e}');assert w<.006
    assert q['dam'].shape==(2,7,2,4) and q['bits'].shape==(24,32) and len(q['err'])==24 and all((d[0]==f).all() and all((d[k]!=d[0]).all() for k in range(1,7)) for d,f in zip(q['dam'],q['fp'])),q['dam'].shape
    print('[cpu] switch tokens, copies, FP16 / FP32 rows, null lane = F, widths told to the kernel, codec write counts, file: PASS')
if __name__=='__main__': cpu() if CPUT else main()
