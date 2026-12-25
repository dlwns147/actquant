"""dyn106s.py = dyn106.py (unchanged for every old arm) + arm SP: meta.kv may be a list of 8 WIDTHS (2 or 3), one per attention layer, from the first prompt token on, prompt attention too (chunk169 read per layer).
dyn106.py (step 106): free generation with REAL dynamic allocation. Driver = E-0191 cmp191.py on br185.py (deployed engine with compensation), joined with (nothing edited):
  state  exact -> codec at meta.sw CACHED tokens (prompt included): replay104.narrow (whole state encoded once by the prefill's codec at the phase the next step decodes with, queue empty), then rsr. Before it every write is rounded to FP16 as in
         E-0193 brj193.py:10-12, the last one before the conversion too. sw 0: the plan from the first prompt token (= the deployed arm); null: never
  KV     meta.kv = 3 | 2 (that width from the first prompt token, prompt attention too) or a list of 8 cached lengths: attention layer i goes 3 -> 2 bit at kv[i] (engine98f chain, native 2-bit arena; later tokens written at 2 bit) with the slope put right:
         E-0193 brk193s.py 'gain', imported, with its arena check on the first 32 layer switches
Both act right after the step that makes the cached count equal to the switch time; the next token is the first one read under the new widths. A forced prefix (enforced end, end rule) passes the same switches at the same counts.
LEDGER, read from the engine's own rows after every step: state 25,165,824 (FP16) or the plan's bytes + exact KV window 8,388,608 (allocated once) + 1 / 8 of 851,968 (3 bit) or 589,824 (2 bit) per block of 128 stored tokens and layer, scales in; must stay <= meta.M.
COMPUTED live bytes, not the allocation (arenas are allocated at 3 bit to the end, the exact slab is FP32): measured peak is owed.
OUT.d106.npz: per row largest ledger, M, state switch, conversion error, layer switches, last cached count.   usage: dyn106.py --spec S --out O  |  dyn106.py cpu106"""
import os,sys,json,types,numpy as np
CPUT=sys.argv[1:]==['cpu106']
if CPUT: sys.argv=sys.argv[:1];os.environ['E93_MF']='4'
os.environ['E193_UNTIL']='[128,128,128,128,128,128,128,128]';os.environ['E193_RQ']='gain'      # only to import brk193s; the times are per row, below
D0=os.path.dirname(os.path.abspath(__file__));sys.path[:]=[p for p in sys.path if os.path.abspath(p or '.')!=D0]
import torch
import score98 as S8     # the engine's; E-0194/code has a scorer of the same name
assert hasattr(S8,'stage_of'),S8.__file__
sys.path+=[D0,os.path.join(D0,'..','..','E-0193','code')]
import replay104 as R
import brk193s as KS
import engine98f as EF,packed98 as P,chunk169,gen98 as G98
G98.kv_specs=KS.B.k0      # the engine is built with its own KV 3 bit, so arenas hold every width
C,BN,BR,T,d170=R.C,R.BN,R.BR,R.T,R.d170;XB,WIN,B3,B2=25165824,8388608,851968,589824;HB=lambda b:b*2048+256+(1024 if b==2 else 256)
class D: pw=None;att=[];npw=[];rows=[];M=[];mx=None;last=None;sx={};lay=[];bad=[];tt={};nst=0;hmax=0.;pb=0;by=None
mix=lambda k:isinstance(k,list) and set(k)<={2,3}
def install(rows):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as AF
    f0=AF['sdpa'];assert getattr(f0,'_e169',False)
    def at(module,*a,**k):
        w=D.pw
        if w is None: return f0(module,*a,**k)
        o=chunk169.CK['w'];chunk169.CK['w']=w[D.att.index(module.layer_idx)];D.npw.append((module.layer_idx,chunk169.CK['w']))
        try: return f0(module,*a,**k)
        finally: chunk169.CK['w']=o
    at._e169=True;AF['sdpa']=at
    R.inst0();R.ls126.step_ls=C.step_cmp;ap0,b0,P0=BR.apply185,BN.EI.build,EF.EngineF._pack_rows;N=len(rows);D.rows=rows;sw=[x['meta']['sw'] for x in rows];kv=[x['meta']['kv'] for x in rows];D.M=[x['meta']['M'] for x in rows];T.ex=[s!=0 for s in sw];pl=[len(x['prompt_ids']) for x in rows]
    for s,k,p in zip(sw,kv,pl): assert (s is None or s==0 or s>p) and (k in(2,3) or mix(k) and len(k)==8 or len(k)==8 and all(u%128==0 and u>p for u in k)),(s,k,p)
    def apply(eng,sl,todo,rid2row,hook):
        for r,a in todo:
            assert a==(['exact'] if T.ex[r] else ['rsr']) and len(sl.items[r]['_gen'])==1,(r,a)
            if a==['exact']: R.exact(sl.state['S'],r)
        rs=[(r,a) for r,a in todo if a==['rsr']]
        if rs: ap0(eng,sl,rs,rid2row,hook)
    def pack(s,sl):
        live=[r for r in range(N) if sl.items[r] is not None];old={r:[sl.rows[r][i][2] for i in s.att] for r in live};P0(s,sl)
        for r in live:
            n=int(sl.lens[r])
            for q,(i,c) in enumerate(zip(s.att,old[r])):
                if sl.rows[r][i][2]!=c: D.lay.append((r,q,n));D.bad+=[('layer switched late',r,q,n)]*(n!=kv[r][q])
            if n==sw[r]:
                for d in sl.state['S'].values(): d['f32'][r]=d['f32'][r].half().float()
                e=R.narrow(s.state_store,sl.state['S'],r);T.err[r]=e;ap0(s,sl,[(r,['rsr'])],None,None);D.sx[r]=n;D.tt[r]=int(d170.TT[r]);print(f'[dyn106] row {r} {rows[r]["rid"]}: state FP16 -> codec at {n} cached tokens, phase {D.tt[r]-1}, relative squared error median {np.median(e):.5f} max {e.max():.5f}',flush=True)
        led(s,sl,live)
    def led(s,sl,live):
        for r in live:
            nb=sl.done.get(r,0)//128;b=(XB if T.ex[r] and r not in D.sx else D.pb)+WIN+sum({3:B3,2:B2}[sl.rows[r][i][0][sl.rows[r][i][2]][0]]//8*nb for i in s.att);n=int(sl.lens[r]);D.last[r]=n;D.mx[r]=max(D.mx[r],b)
            if N<=8: D.by[r,n]=b
    def build(*a,**k):
        eng,ctx=b0(*a,**k);T.eng=eng;A=len(eng.att);D.pb=sum(HB(int(b)) for q in range(24) for b in eng.state_store.lay[q].bits)+8*264*768+96;D.mx=np.zeros(N,np.int64);D.last=np.zeros(N,np.int64);D.by=np.zeros((N,max(p+x['n_end'] for p,x in zip(pl,rows))+1),np.int64) if N<=8 else None
        assert A==8 and all(2*A*eng.nkv*P.part_bytes(w,128,eng.hd)==z for w,z in((3,B3),(2,B2))) and 2*A*eng.nkv*EF.W*eng.hd*2==WIN,'KV bytes';c=[0];pf,st,sp0=eng.prefill,eng.step,eng.specs_of;half=[r for r in range(N) if T.ex[r] and sw[r] is not None];assert not half or len(half)==sum(T.ex),'FP16 and FP32 exact rows in one batch'
        def prefill(ids,*b,**q):
            r=c[0];c[0]+=1;assert list(ids)==rows[r]['prompt_ids'];BR.B.FP['on']=T.ex[r];w0=chunk169.CK['w'];assert w0==3;chunk169.CK['w']=2 if kv[r]==2 else 3;D.cur=r;D.att=list(eng.att);D.pw=kv[r] if mix(kv[r]) else None;D.npw=[]
            try: out=pf(ids,*b,**q)
            finally: BR.B.FP['on']=False;chunk169.CK['w']=w0;D.pw=None
            if mix(kv[r]) and len(ids)>1: assert sorted(set(D.npw))==sorted(zip(D.att,kv[r])),('prompt widths by layer',D.npw)
            e=-(-len(ids)//128);want=1 if T.ex[r] else e;assert len(d170.TC)==24 and set(d170.TC.values())=={want},('encodes of the prompt',d170.TC,want);d170.TC.update({q:e for q in d170.TC});return out
        def specs(L):      # read by join right after the row's prefill
            r=D.cur;assert L==pl[r];return S8.specs_static(eng.att,list(kv[r]),list(kv[r])) if mix(kv[r]) else sp0(L) if kv[r]==3 else S8.specs_static(eng.att,[2]*A,[2]*A) if kv[r]==2 else S8.specs_chain(eng.att,[(3,2)]*A,[[u] for u in kv[r]])
        def step(sl,toks,m=None):
            live=[r for r in range(N) if sl.items[r] is not None]
            if D.nst==0: led(eng,sl,live)
            for r in [r for r in D.tt if sl.items[r] is not None]: D.bad+=[('phase moved between conversion and step',r)]*(int(d170.TT[r])!=D.tt[r])
            D.tt.clear()
            if any(r in live and r not in D.sx for r in half):      # what the step reads is an FP16 value; slabs of codec and ended rows are idle, so the whole slab is rounded
                for d in sl.state['S'].values():
                    h=d['f32'].half();d['f32'].copy_(h)
                    if D.nst%512==0: i=torch.tensor([r for r in half if r in live and r not in D.sx],device=eng.dev);D.hmax=torch.maximum(torch.as_tensor(D.hmax,device=eng.dev),h[i].abs().max().float())
            D.nst+=1;return st(sl,toks,m)
        eng.prefill,eng.step,eng.specs_of=prefill,step,specs;return eng,ctx
    BR.apply185,BN.EI.build,EF.EngineF._pack_rows=apply,build,pack
def finish(out):
    C.finish(out);rows=D.rows;N=len(rows);bad=D.bad;g=T.eng.graph_info;p=[len(x['prompt_ids']) for x in rows];w=torch.stack([C.CS[q][1][...,0] for q in range(24)],1).cpu().numpy();M=np.array(D.M)
    if '--no-graph' not in sys.argv and not(g['failed'] is None and g['replays']>0): bad.append(('graph',g))
    for r,x in enumerate(rows):
        s=x['meta']['sw'];k=x['meta']['kv'];a=p[r] if s==0 else D.sx.get(r,D.last[r]);n=D.last[r]-a
        if not (w[r]==n).all(): bad.append(('codec writes',x['rid'],int(n),w[r].min(),w[r].max()))
        if s and (D.last[r]>=s)!=(r in D.sx): bad.append(('state switch',x['rid'],s,int(D.last[r])))
        want=[u for u in k if u<=D.last[r]] if isinstance(k,list) and not mix(k) else [];got=[n for q,_,n in D.lay if q==r]
        if sorted(want)!=sorted(got): bad.append(('layer switches',x['rid'],want,got))
    if (D.mx>M).any(): bad.append(('over M',[(rows[r]['rid'],int(D.mx[r])) for r in np.where(D.mx>M)[0][:4]]))
    if not np.isfinite(float(D.hmax)): bad.append('FP16 overflow')
    kw,vw=(max(x[i] for x in KS.CK) if KS.CK else 0. for i in(0,1));n=max(KS.N['n'],1)
    if max(kw,vw)>=.02 or KS.N['off']>=.25 or len(KS.CK)!=min(32,len(D.lay)): bad.append(('KV arena',len(KS.CK),kw,vw,KS.N['off']))
    e=np.stack([T.err[r] for r in sorted(T.err)]) if T.err else np.zeros(0);np.savez_compressed(out+'.d106.npz',rids=[x['rid'] for x in rows],maxb=D.mx,M=M,last=D.last,plen=p,state=[D.sx.get(r,-1) for r in range(N)],lay=np.array(D.lay).reshape(-1,3),err=e,**({} if D.by is None else dict(ledger=D.by)))
    print(f'[dyn106] {N} rows, plan state {D.pb} B; largest ledger {D.mx.max()} of M {M.min()} ({(D.mx/M).max():.4f}); state conversions {len(D.sx)}'+(f' (relative squared error, median {np.median(e):.4f}), largest |state| held in FP16 {float(D.hmax):.1f}' if D.sx else '')+f'; layer switches {len(D.lay)}, slope of stored values {KS.N["sl0"]/n:.3f} -> {KS.N["sl1"]/n:.3f}, arena check of {len(KS.CK)}: worst K {kw:.1e} V {vw:.1e}; graph {g}',flush=True);print('[dyn106] '+('ALL CHECKS PASS' if not bad else f'FAIL (output written), {len(bad)}: {bad[:6]}'),flush=True);assert not bad
def main():
    arg=lambda n:sys.argv[sys.argv.index(n)+1];S=json.load(open(arg('--spec')));rows=S['rows'];assert BN.EI.MF==len(rows),BN.EI.MF;assert os.path.basename(os.environ['E168_PLAN'])==S['plan']+'.pt' and C.NAME==S['cmp'],(os.environ['E168_PLAN'],C.NAME,S['plan'],S['cmp'])
    BN.install=lambda:install(rows);BN.main();finish(arg('--out'))
# ---------------------------------------------------------------- CPU test: everything but the model and the layer kernels (those: replay104.py cpu)
def cpu():
    import tempfile,gdn126 as G,trishim190 as TR,fitref168
    torch.set_grad_enabled(False);f0=TR.fake
    def fake():      # = replay104.cpu
        m=f0();tl=m['triton.language'];t=TR.T;tl.exp2=TR.f1(torch.exp2);tl.sqrt_rn=TR.f1(torch.sqrt);tl.broadcast_to=lambda x,s:t(x.t.expand(s),x.d);tl.extra.cuda=types.SimpleNamespace(libdevice=tl.extra.libdevice);m['triton'].next_power_of_2=lambda n:1<<(n-1).bit_length();return m
    TR.fake=fake;fitref168._RF=TR.load_mods(('statequant.kernels._stepquant_triton','ref163')).ref163;cp=torch.device('cpu');sp=R.SD+'s106.json';S=json.load(open(sp));rows=S['rows'];N=len(rows);assert N==4
    for x in rows: x['prompt_ids']=x['prompt_ids'][:290];x['n_end']=1000-len(x['prompt_ids'])
    tmp=tempfile.mkdtemp();json.dump(S,open(tmp+'/s.json','w'));pl=torch.load(os.environ['E168_PLAN'],map_location='cpu',weights_only=False)['plan'];pl={q:(torch.as_tensor(np.asarray(pl[q][0])),torch.as_tensor(np.asarray(pl[q][1])).float()) for q in pl};z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t);u8=torch.uint8
    lay={q:G.Lay(*pl[q],cp) for q in range(24)};st={q:dict(codes=z(N,L.NB,t=u8),aux=z(N,L.NA,t=torch.float16),qp=z(N,8,32,128,t=u8),qps=z(N,8,32),qv=z(N,8,32,128,t=u8),qvs=z(N,8,32),f32=z(N,32,128,128),mode=torch.ones(N,dtype=torch.int32)) for q,L in lay.items()};ss=types.SimpleNamespace(lay=lay,dev=cp,base=types.SimpleNamespace(plan=pl,_pd={},group=32))
    d170.TT=d170.SB=z(N,t=torch.int32);C.CS.clear();torch.cuda.synchronize=lambda *a:None;g=torch.Generator().manual_seed(0);Tc=2048;att=list(range(3,32,4));e0=types.SimpleNamespace(probe={i:dict(kind='static',bk=3,bv=3) for i in att},nkv=4,hd=256,dev=cp,capture=None);lys={i:P.ArenaLayer(e0,i,Tc) for i in att};sl=types.SimpleNamespace(state={'S':st},items=[None]*N,lens=torch.zeros(N,dtype=torch.long),done={},rows=[None]*N,cache=types.SimpleNamespace(layers=lys),set_meta=lambda r:None);seen=[];noise=torch.randn(997,4,256,generator=g).to(torch.bfloat16)
    def pf(ids): L=len(ids);seen.append((BR.B.FP['on'],chunk169.CK['w']));d170.TC.clear();d170.TC.update({q:1 if BR.B.FP['on'] else -(-L//128) for q in range(24)})
    half=[]
    def cmpstub(GS,s,q,*a):
        d=a[7];md=d['mode'];C.CS.setdefault(q,(None,z(N,32,5)))[1][md>=2,:,0]+=1
        if q==5: half.append((d['f32'][0].half().float()==d['f32'][0]).all().item() or int(md[0])!=0);d['f32'].mul_(1.0001)
        if q==23: d170.TT.add_(1)
    class Eng:
        _target=staticmethod(lambda n:(n-128)//128*128 if n>128 else 0)
        def step(s,sl_,toks,m=None):
            for q in range(24): R.ls126.step_ls(None,None,q,*[None]*6,lay[q],st[q],None,True,N,32,16,128,128,8,4,{},{})
            for i in att:
                for r in range(N): n=int(sl_.lens[r]);lys[i].wk[r][:,n%256]=noise[(n*7+i)%997];lys[i].wv[r][:,n%256]=noise[(n*3+i)%991]
            for r in range(N): sl_.lens[r]+=sl_.items[r] is not None
            EF.EngineF._pack_rows(s,sl_)
    eng=Eng();vars(eng).update(state_store=ss,dev=cp,prefill=pf,att=att,nkv=4,hd=256,graph_info=dict(failed=None,replays=1),specs_of=lambda L:S8.specs_static(att,[3]*8,[3]*8));KS.p0=P.EngineArena._pack_rows;BN.EI.build=lambda *a,**k:(eng,None);C.step_cmp=cmpstub
    def loop():
        e,_=BN.EI.build()
        for r,x in enumerate(rows):
            L=len(x['prompt_ids']);e.prefill(list(x['prompt_ids']));q_=e.specs_of(L);t=e._target(L);sl.rows[r]={i:[*P.stages_of(q_[i],Tc),0] for i in att};d170.TT[r]=d170.TC[0];sl.lens[r]=L;sl.done[r]=t;sl.items[r]=dict(x=x,_gen=[0])
            for i in att:
                wk,wv,T_=sl.rows[r][i][0][0]
                if t: X=torch.randn(4,t,256,generator=g).to(torch.bfloat16);lys[i].put(r,'K',wk,T_,X,0);lys[i].put(r,'V',wv,T_,X.flip(1),0)
            for q in range(24): st[q]['f32'][r]=torch.randn(32,128,128,generator=torch.Generator().manual_seed(q))
        while any(sl.items):
            td=[(r,a) for r,it in enumerate(sl.items) if it for t,a in it['x']['sched'] if t==len(it['_gen'])]
            if td: BR.apply185(e,sl,td,None,None)
            e.step(sl,None,N)
            for r,it in enumerate(sl.items):
                if it: it['_gen'].append(0); sl.items[r]=it if len(it['_gen'])<it['x']['n_end'] else None
    BR.main=loop;BR.EF.MF=N;P.MF=N;sys.argv+=['--spec',tmp+'/s.json','--out',tmp+'/o'];main();q=np.load(tmp+'/o.d106.npz');assert seen==[(True,3),(False,3),(False,3),(False,2)] and all(half),seen;m=rows[0]['meta']
    assert q['state'].tolist()==[m['sw'],-1,-1,-1] and [n for r,i,n in q['lay'] if r==0]==m['kv'] and len(q['lay'])==16;L=q['ledger'];nb=lambda n:(n-128)//128;f=lambda r,n:int(L[r,n]);assert f(0,m['sw']-1)==XB+WIN+B3*nb(m['sw']-1) and f(0,m['sw'])==D.pb+WIN+B3*nb(m['sw']) and f(0,999)==f(3,999)==D.pb+WIN+B2*nb(999) and f(2,999)==D.pb+WIN+B3*nb(999),(L[:,999],D.pb);print('[cpu] switch tokens, per-row widths, prompt settings, FP16 before every read, ledger against its formula: PASS')
if __name__=='__main__': cpu() if CPUT else main()
