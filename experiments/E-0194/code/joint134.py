"""joint134.py = joint133.py + W32, D32. joint133.py = joint132.py + HX1017. joint132.py = joint114.py that takes only the plans E32, D32e, DB7 (step 132). joint114.py = joint113.py that also takes HX1017 + P103_HX1017 (arm KC, step 114). joint113.py = joint112c.py, state bytes of the ledger from the spec (pb). joint109.py = joint107.py for the states U4S / U6 (step 109; plan bytes from the spec). joint107.py (step 107) = joint105.py (copied; its docstring holds for arms E, St, LzS, LzK, W<s>h) + arm LzO, for free or prefix-forced generation (mode 'gen').
  LzO  (arm KB, KV only) HX1017 + HX1017_u2 state from the first prompt token, exactly as St; prompt attention and new KV blocks at 3 bit; the OLDEST 3-bit block of 128 tokens (all 8 attention layers, K and V) goes to 2 bit only when a new one does not fit
  LzK  (arm JB, joint) FP16 state + 3-bit blocks; oldest block to 2 bit when a new one does not fit; when even all blocks at 2 bit do not fit, the state is converted once (HX1017 + compensation) and the freed bytes take new blocks at 3 bit
       The block whose arrival forces the conversion is itself stored at 2 bit, with every older one (joint105's policy, unchanged); the next ones enter at 3 bit
Cap = meta.M for every item. Decided after every step from the row's cached tokens alone, before the block that completes is stored: a forced prefix (end rule, enforced end) passes the same policy at the same counts.
LIMIT: the arena has one width per (row, layer), so 2-bit blocks sit in the 3-bit layout (codes 0..3, max' = min + 7 steps: the values of a 2-bit store up to BF16 rounding). BYTES ARE THE LEDGER'S (computed), not the allocation's; the two copies during a conversion are not counted; measured peak is owed.
Differences from joint105.py: LzO; in 'gen' without a row E the whole FP32 slab is rounded to FP16 in place before a step (slabs of codec and ended rows are idle), as dyn106.py; J107_CHK=1 reads the stored widths back at every new block (else every 16th); output OUT.j107.npz.
usage: joint107.py --spec S --out O  |  joint107.py cpu107 (needs specs/s107.json)"""
import os,sys,json,types,numpy as np
CPUT=sys.argv[1:]==['cpu107']
if CPUT: sys.argv=sys.argv[:1];os.environ['E93_MF']='6'
D0=os.path.dirname(os.path.abspath(__file__));sys.path[:]=[p for p in sys.path if os.path.abspath(p or '.')!=D0]
import torch
import score98 as S8     # the engine's; E-0194/code has a scorer of the same name, so it is loaded before this folder is on the path
assert hasattr(S8,'stage_of'),S8.__file__
sys.path.append(D0)
import replay104 as R
import engine98f as EF,engine93hq as Q,packed98 as P,chunk169
C,BN,BR,T,d170=R.C,R.BN,R.BR,R.T,R.d170
XB,WIN,B3,B2=25165824,8388608,851968,589824;HB=lambda b:b*2048+256+(1024 if b==2 else 256);PB=json.load(open(sys.argv[sys.argv.index('--spec')+1]))['pb']
size=lambda x,b:(XB if x else PB)+WIN+sum(B3 if w==3 else B2 for w in b)
tgt=lambda n:(n-128)//128 if n>128 else 0
budget=lambda last:PB+WIN+B2*tgt(last)
PLAN=('St','LzO')      # state under the plan from the first prompt token
class Row:
    """ledger of one row: x = exact state, b = width of every packed block, a = number of leading 2-bit blocks"""
    def __init__(s,j,nb,M): s.j,s.M,s.x=j,M,j not in PLAN;s.b=[2 if j=='St' else 3]*nb;s.a=nb if j=='St' else 0;s.w=int(j[1:-1]) if j[0]=='W' else None;s.sx=None;s.first=None;s.mx=s.now()
    def now(s): return size(s.x,s.b)
    def add(s,k,n):
        """k new blocks after n cached tokens -> (old blocks to narrow (from, to), new blocks to write at 2 bit, convert the state?)"""
        n0,a0,x0=len(s.b),s.a,s.x;s.b+=[2 if s.j=='St' else 3]*k;s.a+=k*(s.j=='St')
        while s.j[:2]=='Lz' and s.now()>s.M:
            if s.x and (s.j=='LzS' or s.a==len(s.b)): s.x=False;s.sx=n
            else: assert s.a<len(s.b),('does not fit',s.j,n,s.now(),s.M);s.b[s.a]=2;s.a+=1
            s.first=s.first or n
        return (a0,min(s.a,n0)) if s.a>a0 and a0<n0 else None,list(range(max(a0,n0),s.a)) if s.j!='St' else [],x0 and not s.x
# ---------------------------------------------------------------- 2-bit groups in the 3-bit layout. Groups of 128 on the last axis
bf=lambda x:x.to(torch.bfloat16)
def level(mn,mx2): mn,mx2=bf(mn).float(),bf(mx2).float();return bf(mn+7*((mx2-mn)/3)),bf(mn)     # what a 2-bit store keeps (min, max in BF16) -> (max', min) of the 3-bit layout
def conv2(c,mx,mn):
    """3-bit codes [..., 128], max, min [...] -> 2-bit codes, max', min: brk193s 'gain' (the codes of rounding the stored value again, offset and step refitted to the stored values); also squared error and energy about the mean, in 3-bit steps"""
    r=c.float();mx,mn=mx.float(),mn.float();d=((mx-mn)/7).clamp_min(1e-10);k=(r*3/7).round();g=k*7/3;m=r.mean(-1);u=g.mean(-1);q=r-m[...,None];e=(q*q).sum(-1);sl=((q*g).sum(-1)/e.clamp_min(1e-9)).clamp_min(.5);A=m-u/sl;B=7/(3*sl);ok=mx>mn
    X,N=level(torch.where(ok,mn+d*A,mn),torch.where(ok,mn+d*(A+3*B),mn));return k.int(),X,N,((A[...,None]+k*B[...,None]-r)**2).sum()*1.,e.sum()
def view(Ly,r,role,a,b):
    """codes, max, min of blocks [a, b) as views of the 3-bit arena; groups on the last axis once unpacked"""
    c,mx,mn=Ly.view(r,role,3,Ly.Tcap);return (c[:,:,a*12:b*12],mx[:,:,a:b],mn[:,:,a:b]) if role=='K' else (c[:,a*128:b*128],mx[:,a*128:b*128],mn[:,a*128:b*128])
def codes(c,mx): return Q.unpack3_codes(c).reshape(*mx.shape,128)
def store(v,k,X,N): v[0].copy_(Q.pack3(k.reshape(*k.shape[:-2],-1)));v[1].copy_(X);v[2].copy_(N)
def lower(Ly,r,a,b,acc=None):
    for i,role in enumerate('KV'):
        v=view(Ly,r,role,a,b);*z,e,n=conv2(codes(v[0],v[1]),v[1],v[2]);store(v,*z)
        if acc is not None: acc[i,0]+=e;acc[i,1]+=n
def put2(Ly,r,b):
    """block b from the exact window at 2 bit (the window still holds it)"""
    p=torch.arange(b*128,b*128+128,device=Ly.wk.device)%Ly.wk.shape[2]
    for role,w in(('K',Ly.wk),('V',Ly.wv)):
        x=w[r][:,p].float();x=(x.transpose(1,2) if role=='K' else x);x=x.reshape(*x.shape[:2],-1,128);mn,mx=x.amin(-1),x.amax(-1);k=((x-mn[...,None])/((mx-mn)/3).clamp_min(1e-10)[...,None]).round().clamp(0,3).int();store(view(Ly,r,role,b,b+1),k,*level(mn,mx))
def stored(s,sl,r,nb):
    """widths read from the stored codes (2 if every code of the block is <= 3): [layer, K / V, block]"""
    o=[]
    for i in s.att:
        for role in 'KV': v=view(sl.cache.layers[i],r,role,0,nb);k=codes(v[0],v[1]);o.append(3-(k.amax((0,1,3)) if role=='K' else k.reshape(k.shape[0],nb,-1).amax((0,2))).le(3).int())
    return torch.stack(o).reshape(len(s.att),2,nb).cpu().numpy()
half=lambda j:j[0] in'LW' and j not in PLAN      # rows whose precise state is FP16
CHK=os.environ.get('J107_CHK')=='1'
class J: K=4;hmax=0.;led={};rows=[];ref=None;kn=None;ke=None;by=None;n2=None;met={};bad=[];chk=0;last={};rep=False;ev={}
def install(rows,rep):
    R.inst0();R.ls126.step_ls=R.step104 if rep else C.step_cmp;ap0,b0,P0=BR.apply185,BN.EI.build,EF.EngineF._pack_rows;N=len(rows);j=[x['meta']['j'] for x in rows];plen=[len(x['prompt_ids']) for x in rows];J.rows=rows;J.rep=rep;assert all(a in('E','St','LzS','LzK') or a=='LzO' and not rep or a[0]=='W' and a[-1]=='h' and rep for a in j);J.K=K=next((i for i in range(1,N) if j[i]=='E'),N) if rep else 1
    if rep: assert N%K==0 and j[:4]==['E','St','LzS','LzK'] and j==j[:K]*(N//K) and all(rows[i][q]==rows[i-i%K][q] for i in range(N) for q in('prompt_ids','hist','n_end'))
    M=[x['meta'].get('M') or budget(x['meta']['last']) for x in rows];T.ex=[a not in PLAN for a in j];w0k=[2 if a=='St' else 3 for a in j]      # KV width of the prompt
    def apply(eng,sl,todo,rid2row,hook):
        for r,a in todo:
            assert a==(['exact'] if T.ex[r] else ['rsr']) and len(sl.items[r]['_gen'])==1,(r,a)
            if a==['exact']: R.exact(sl.state['S'],r,[r+1] if rep and j[r]=='E' else ())
        rs=[(r,a) for r,a in todo if a==['rsr']]
        if rs: ap0(eng,sl,rs,rid2row,hook)
    def rnd(S,r):
        for d in S.values(): d['f32'][r]=d['f32'][r].half().float()
    def pack(s,sl):
        late=[]
        for r,L in J.led.items():
            if sl.items[r] is None: continue
            n=int(sl.lens[r]);t,d0=s._target(n),sl.done.get(r,0)
            if t>d0:
                assert (t-d0)%128==0 and d0==128*len(L.b),(r,n,t,d0,len(L.b));old,new,cx=L.add((t-d0)//128,n)
                if old:
                    for i in s.att: lower(sl.cache.layers[i],r,*old,J.ke[r])
                if new or cx: late.append((r,n,new,cx))
                if old or new or cx: J.ev[r]=J.ev.get(r,0)+1
            if L.w==n: L.x=False;L.sx=L.first=n;late.append((r,n,[],True))
        P0(s,sl)
        for r,n,new,cx in late:
            for b in new:
                for i in s.att: put2(sl.cache.layers[i],r,b)
            if cx: rnd(sl.state['S'],r);e=R.narrow(s.state_store,sl.state['S'],r);T.err[r]=e;ap0(s,sl,[(r,['rsr'])],None,None);print(f'[j107] row {r} {rows[r]["rid"]}: state converted at {n} tokens, {sum(w==2 for w in J.led[r].b)} of {len(J.led[r].b)} KV blocks at 2 bit, ledger {J.led[r].now()}',flush=True)
        for r,L in J.led.items():
            if sl.items[r] is None: continue
            n=int(sl.lens[r]);b=L.now();L.mx=max(L.mx,b);J.by[r,n]=b;J.n2[r,n]=L.a;J.last[r]=n
            if j[r][:2]=='Lz' and b>M[r]: J.bad.append(('over M',r,n,b,M[r]))
        for r in range(N):      # what is stored against the ledger
            L=J.led[r]
            if sl.items[r] is None or j[r][:2]!='Lz' or not L.first: continue
            n=int(sl.lens[r])
            if rep and j[r]=='LzK' and r not in J.met and not J.led[r-1].x and not L.x and J.led[r-1].b==L.b: J.met[r]=n
            m=J.met.get(r) if rep else None
            if (m and n>=m and (n==m or sl.done[r]>J.chk_d.get(r,0))) or (not rep and sl.done[r]>J.chk_d.get(r,0) and (CHK or len(L.b)%16==0)):
                J.chk_d[r]=sl.done[r];w=stored(s,sl,r,len(L.b));J.chk+=1;ok=(w==np.array(L.b)).all() and all(int(d['mode'][r])==(0 if L.x else 2) for d in sl.state['S'].values())
                if m: v=stored(s,sl,r-1,len(L.b));ok=ok and (v==w).all() and all(int(d['mode'][r-1])==2 for d in sl.state['S'].values())
                if not ok: J.bad.append(('stored widths',r,n))
    def build(*a,**k):
        eng,ctx=b0(*a,**k);T.eng=eng;dev=eng.dev;A=len(eng.att);bits=[int(b) for q in range(24) for b in eng.state_store.lay[q].bits];assert sum(map(HB,bits))+8*264*768+96==(6997856 if json.load(open(sys.argv[sys.argv.index("--spec")+1]))["plan"]=="I7" else PB),'plan bytes'
        assert A==8 and all(2*A*eng.nkv*P.part_bytes(w,128,eng.hd)==z for w,z in((3,B3),(2,B2))) and 2*A*eng.nkv*EF.W*eng.hd*2==WIN and all(eng._target(n)==128*tgt(n) for n in(100,128,129,255,256,257,1000)),'KV bytes'
        end=max(p+x['n_end'] for p,x in zip(plen,rows))+1;J.by=np.zeros((N,end),np.int64);J.n2=np.zeros((N,end),np.int16);J.ke=torch.zeros(N,2,2,device=dev);J.chk_d={};J.nst=0;c=[0];pf,st,sp0,at0=eng.prefill,eng.step,eng.specs_of,eng.attend
        if rep: T.ref=torch.arange(0,N,device=dev)//K*K;T.num=torch.zeros(24,N,4,device=dev);J.kn=torch.zeros(A,N,2,device=dev);T.kl=torch.full((N,end),float('nan'),device=dev);T.rd=torch.full((N,end,24,2),float('nan'),dtype=torch.float16,device=dev);J.ka=torch.full((N,end,A),float('nan'),dtype=torch.float16,device=dev)
        def prefill(ids,*b,**q):
            r=c[0];c[0]+=1;assert list(ids)==rows[r]['prompt_ids'];BR.B.FP['on']=T.ex[r];w0=chunk169.CK['w'];assert w0==3;chunk169.CK['w']=w0k[r];J.cur=r
            try: out=pf(ids,*b,**q)
            finally: BR.B.FP['on']=False;chunk169.CK['w']=w0
            e=-(-len(ids)//128);want=1 if T.ex[r] else e;assert len(d170.TC)==24 and set(d170.TC.values())=={want},('encodes of the prompt',d170.TC,want);d170.TC.update({q:e for q in d170.TC});return out
        def specs(L):      # read by join, right after the row's prefill
            assert L==plen[J.cur];return sp0(L) if w0k[J.cur]==3 else S8.specs_static(eng.att,[2]*A,[2]*A)
        def attend(module,*b,**q):
            o=at0(module,*b,**q);x=o.reshape(N,-1).float();y=x[T.ref];J.kn[eng.att.index(module.layer_idx)].copy_(torch.stack([(x-y).square().sum(-1),y.square().sum(-1)],-1));return o
        def step(sl,toks,m=None):
            if not J.led:
                for r in range(N):
                    J.led[r]=Row(j[r],sl.done[r]//128,M[r]);assert sl.done[r]==128*tgt(plen[r]) and all(sl.rows[r][i][0][0][:2]==(w0k[r],)*2 for i in eng.att)
                    if j[r][:2]=='Lz' and J.led[r].now()>M[r]: J.bad.append(('the prompt does not fit precisely',r))
            hf=[r for r in range(N) if half(j[r]) and J.led[r].x and sl.items[r] is not None]
            if hf and not rep and 'E' not in j:
                for d in sl.state['S'].values():
                    x=d['f32'];y=x.half();x.copy_(y)
                    if J.nst%512==0: J.hmax=torch.maximum(torch.as_tensor(J.hmax,device=dev),y[torch.tensor(hf,device=dev)].abs().max().float())
            elif hf:      # what the step reads is an FP16 value
                i=torch.tensor(hf,device=dev)
                for d in sl.state['S'].values():
                    h=d['f32'][i].half();d['f32'][i]=h.float()
                    if J.nst%256==0: J.hmax=torch.maximum(torch.as_tensor(J.hmax,device=dev),h.abs().max().float())
            J.nst+=1
            if not rep: return st(sl,toks,m)
            live=[r for r in range(N) if sl.items[r] is not None];p=[int(sl.lens[r]) for r in live];lg=st(sl,toks,m);i,q=torch.tensor(live,device=dev),torch.tensor(p,device=dev);l=torch.log_softmax(lg.reshape(N,-1).float(),-1)
            kl=torch.cat([(y.exp()*(y-l[b:b+16].double())).sum(-1).float() for b in range(0,N,16) for y in(l[T.ref[b:b+16]].double(),)])
            T.kl[i,q]=kl[i];z=T.num;T.rd[i,q]=torch.stack([z[...,0]/z[...,1],z[...,2]/z[...,3]],-1).transpose(0,1)[i].half();J.ka[i,q]=(J.kn[...,0]/J.kn[...,1]).T[i].half();return lg
        eng.prefill,eng.step,eng.specs_of=prefill,step,specs
        if rep: eng.attend=attend
        return eng,ctx
    BR.apply185,BN.EI.build,EF.EngineF._pack_rows=apply,build,pack
def finish(out):
    C.finish(out);rows=J.rows;N=len(rows);bad=J.bad;j=[x['meta']['j'] for x in rows];p=[len(x['prompt_ids']) for x in rows];g=T.eng.graph_info;L=[J.led[r] for r in range(N)];sx=np.array([p[r] if j[r] in PLAN else L[r].sx or -1 for r in range(N)]);first=np.array([l.first or -1 for l in L]);la=np.array([J.last.get(r,p[r]) for r in range(N)]);M=np.array([l.M for l in L]);mx=np.array([l.mx for l in L]);w=torch.stack([C.CS[q][1][...,0] for q in range(24)],1).cpu().numpy();ke=J.ke.cpu().numpy()
    if '--no-graph' not in sys.argv and not(g['failed'] is None and g['replays']>0): bad.append(('graph',g))
    for r in range(N):
        n=0 if sx[r]<0 else la[r]-sx[r]
        if not (w[r]==n).all(): bad.append(('codec writes',rows[r]['rid'],n,w[r].min(),w[r].max()))
        if j[r] in('St','LzS','LzK','LzO') and mx[r]>M[r]: bad.append(('over M',rows[r]['rid'],mx[r],M[r]))
    for a in dict.fromkeys(j):
        i=[r for r in range(N) if j[r]==a];f=lambda x:(lambda x:f'{int(np.median(x))} [{x.min()}, {x.max()}]' if len(x) else 'never')(np.array([v for v in x if v>=0]))
        print(f'[j107] {a}: rows {len(i)}, largest ledger {mx[i].max()} B (budget {M[i].min()} to {M[i].max()}; largest share {(mx[i]/M[i]).max():.4f}), first release {f(first[i])}, state under the plan from {f(sx[i])}, 2-bit blocks at the end {f([L[r].a for r in i])} of {f([len(L[r].b) for r in i])}'+(f', KV 3 -> 2 relative squared error K {ke[i,0,0].sum()/ke[i,0,1].sum():.4f} V {ke[i,1,0].sum()/ke[i,1,1].sum():.4f}' if ke[i].sum()>0 else ''),flush=True)
    d=dict(j=j,rids=[x['rid'] for x in rows],plen=p,M=M,maxb=mx,first=first,state=sx,last=la,ledger=J.by,n2=J.n2,ke=ke,err_rows=sorted(T.err),err=np.stack([T.err[r] for r in sorted(T.err)]) if T.err else np.zeros(0))
    if J.rep:
        f=lambda y:y.cpu().numpy().reshape(N//J.K,J.K,*y.shape[1:]);kl,rd=f(T.kl),f(T.rd);met=np.array([J.met.get(r,-1) for r in range(3,N,J.K)]);d.update(kl=kl,tot=rd[...,0],loc=rd[...,1],ka=f(J.ka),met=met,texts=[x['group'] for x in rows[::J.K]]);print('[j107] met at',met.tolist(),'; mean KL',dict(zip(j[:J.K],np.nanmean(kl,(0,2)).round(5).tolist())),'graph',g,flush=True)
        if np.nanmax(np.abs(kl[:,0]))!=0: bad.append('KL of E')
        if (met<0).any(): bad.append(('never met',met.tolist()))
        for t in range(N//J.K):
            f0=first[J.K*t+2];x=kl[t,2:,p[J.K*t]:min([f0]+[int(a[1:-1]) for a in j[4:J.K]])]
            if first[J.K*t+3]!=f0 or np.abs(kl[t,2,:f0]-kl[t,3,:f0])[p[J.K*t]:].max()>0 or np.abs(x-x[:1]).max()>0: bad.append(('the FP16 rows differ before their first release',t))
        q=np.concatenate([kl[t,2,p[J.K*t]:first[J.K*t+2]] for t in range(N//J.K)]);print(f'[j107] FP16 state before the first release: mean KL to the FP32 state {q.mean():.2e}, largest {q.max():.2e} (St {np.nanmean(kl[:,1]):.2e})',flush=True)
        for t in range(N//J.K): i=J.K*t+3;print(f'[j107] {rows[i]["group"]}: prompt {p[i]}, budget {M[i]} B, first release {first[i]}, state LzS {sx[i-1]} LzK {sx[i]}, met at {met[t]}, tokens left after it {la[i]-met[t]}',flush=True)
    if not np.isfinite(float(J.hmax)): bad.append('FP16 overflow')
    np.savez_compressed(out+'.j107.npz',**d);print(f'[j107] largest |state| held in FP16 {float(J.hmax):.1f}; stored widths read back {J.chk} times; '+('ALL CHECKS PASS' if not bad else f'FAIL (output written), {len(bad)}: {bad[:6]}'),flush=True);assert not bad
def main():
    arg=lambda n:sys.argv[sys.argv.index(n)+1];S=json.load(open(arg('--spec')));rows=S['rows'];assert C.NAME==S['cmp']=={'E32':'P124_','W32':'P124_','D32':'P124_','D32e':'P124_','DB7':'P103_','HX1017':'P103_'}[S['plan']]+S['plan'] and BN.EI.MF==len(rows) and S['plan'] in('E32','W32','D32','D32e','DB7','HX1017'),(C.NAME,BN.EI.MF)
    if '--stat-from' not in sys.argv: sys.argv+=['--stat-from','0' if S['mode']=='replay' else '16']
    BN.install=lambda:install(rows,S['mode']=='replay');BN.main();finish(arg('--out'))
# ---------------------------------------------------------------- CPU test
def fake_layer(m,Tc,g,sc=1.):
    e=types.SimpleNamespace(probe={0:dict(kind='static',bk=3,bv=3)},nkv=4,hd=256,dev=torch.device('cpu'),capture=None);return P.ArenaLayer(e,0,Tc)
def cpu():
    torch.set_grad_enabled(False);assert P.G==128 and EF.W==256;g=torch.Generator().manual_seed(0);src=open(os.path.join(D0,'..','..','E-0193','code','brk193s.py')).read();ns=dict(torch=torch,R='gain',N=dict(n=0,sl0=0.,sl1=0.,er0=0.,er1=0.,off=0.,bad=0));exec(src[src.index('def conv('):src.index('k0, v0 =')],ns);A,B=(fake_layer(4,1024,g) for _ in'ab');X={k:bf(torch.randn(4,768,256,generator=g)*torch.rand(4,1,256,generator=g).mul(3)+torch.randn(4,1,256,generator=g)*(k=='K')) for k in'KV'};X['V'][0,5]=0.;w=[]
    for k in'KV': A.put(1,k,3,1024,X[k],0)
    b0=A.ak.clone(),A.av.clone();G0={k:A.get(1,k,3,1024,768) for k in'KV'};acc=torch.zeros(2,2);lower(A,1,0,1,acc);lower(A,1,1,3,acc)
    for r_,W in(('K',A.wk),('V',A.wv)): W[1][:,torch.arange(512,640)%256]=X[r_][:,512:640]
    put2(A,1,4)
    for k,ax in(('K',-2),('V',-1)):
        want=torch.cat([ns['conv'](G0[k][:,:384],ax),X[k][:,512:640]],1);B.clear(1);B.put(1,k,2,1024,want,0);nat=B.get(1,k,2,1024,512).float();got=A.get(1,k,3,1024,768).float();mine=torch.cat([got[:,:384],got[:,512:640]],1);y=G0[k][:,:384].float()
        w.append((float((mine-nat).norm()/nat.norm()),float(((mine-nat).abs()/nat.abs().amax((1,2),keepdim=True)).max()),float((got[:,:384]-y).square().sum()/(y-y.mean(1,keepdim=True)).square().sum())));same=torch.equal(got[:,384:512],G0[k][:,384:512].float()) and torch.equal(got[:,640:],G0[k][:,640:].float());assert same and w[-1][0]<.006 and w[-1][1]<.012,w
    a,b=(b0[0]!=A.ak),(b0[1]!=A.av);assert not a[[0,2,3]].any() and not b[[0,2,3]].any();s=types.SimpleNamespace(att=[0]);sl=types.SimpleNamespace(cache=types.SimpleNamespace(layers=[A]));assert (stored(s,sl,1,6)==np.array([2,2,2,3,2,3])).all();print('[cpu] KV: three blocks narrowed and one written at 2 bit in the 3-bit layout against brk193s.conv + a native 2-bit arena (relative norm, largest difference, narrowing error)',[tuple(round(v,5) for v in x) for x in w],'; other blocks and rows byte for byte the same; conversion error K, V',(acc[:,0]/acc[:,1]).tolist())
    import mk107 as MK;ran=skip=0
    for M in(MK.M,45_000_000,37_000_000):
        for a,n1 in(('LzO','KB'),('LzK','JB')):
            for p in(28,166,568,1543):
                L=Row(a,tgt(p),M);end=p+8192 if M==MK.M else p+1500;F=MK.sim(n1,p,end,M)
                if size(L.x,L.b)>M: assert M!=MK.M and F[p+1] is None;skip+=1;continue      # the prompt itself does not fit precisely
                ran+=1
                for n in range(p+1,end+1):
                    k=tgt(n)-len(L.b)
                    if k: L.add(k,n)
                    assert (L.x,L.a,L.now())==F[n],(a,p,n,L.x,L.a,L.now(),F[n])
    print('[cpu] policy of LzO and LzK = the closed formula of mk107.sim at every token,',ran,'cases, prompt too long for the cap in',skip);assert ran>=18
def glue():
    """install, per-row prefill settings, packing, policy, both conversions, checks and finish on the smoke spec; real: Row, arena (packed98), window, all 24 layers' state conversion, br190's rsr; stubs: model, prefill, layer steps, br185's loop"""
    import tempfile,gdn126 as G,trishim190 as TR,fitref168
    f0=TR.fake
    def fake():      # = replay104.cpu: the fit kernel's source on the CPU
        m=f0();tl=m['triton.language'];t=TR.T;tl.exp2=TR.f1(torch.exp2);tl.sqrt_rn=TR.f1(torch.sqrt);tl.broadcast_to=lambda x,s:t(x.t.expand(s),x.d);tl.extra.cuda=types.SimpleNamespace(libdevice=tl.extra.libdevice);m['triton'].next_power_of_2=lambda n:1<<(n-1).bit_length();return m
    TR.fake=fake;fitref168._RF=TR.load_mods(('statequant.kernels._stepquant_triton','ref163')).ref163
    torch.set_grad_enabled(False);cp=torch.device('cpu');sp=R.SD+'s107.json';S0=json.load(open(sp));rows=S0['rows'];N=len(rows);S0['mode']='gen';o6=[dict(x,n_end=min(x['n_end'],3400)) for x in rows];S0['rows']=rows=o6;tmp=tempfile.mkdtemp();sp=tmp+'/s.json';json.dump(S0,open(sp,'w'));pl=torch.load(os.environ['E168_PLAN'],map_location='cpu',weights_only=False)['plan'];pl={q:(torch.as_tensor(np.asarray(pl[q][0])),torch.as_tensor(np.asarray(pl[q][1])).float()) for q in pl};z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t);u8=torch.uint8
    lay={q:G.Lay(*pl[q],cp) for q in range(24)};st={q:dict(codes=z(N,L.NB,t=u8),aux=z(N,L.NA,t=torch.float16),qp=z(N,8,32,128,t=u8),qps=z(N,8,32),qv=z(N,8,32,128,t=u8),qvs=z(N,8,32),f32=z(N,32,128,128),mode=torch.ones(N,dtype=torch.int32)) for q,L in lay.items()};ss=types.SimpleNamespace(lay=lay,dev=cp,base=types.SimpleNamespace(plan=pl,_pd={},group=32))
    d170.TT=d170.SB=z(N,t=torch.int32);C.CS.clear();T.o1.clear();torch.cuda.synchronize=lambda *a:None;g=torch.Generator().manual_seed(0);Tc=4096;att=list(range(3,32,4));e0=types.SimpleNamespace(probe={i:dict(kind='static',bk=3,bv=3) for i in att},nkv=4,hd=256,dev=cp,capture=None);lys={i:P.ArenaLayer(e0,i,Tc) for i in att};sl=types.SimpleNamespace(state={'S':st},items=[None]*N,lens=torch.zeros(N,dtype=torch.long),done={},rows=[None]*N,cache=types.SimpleNamespace(layers=lys),set_meta=lambda r:None);nop=types.SimpleNamespace(step=lambda *a,**k:None);seen=[]
    def pf(ids): L=len(ids);seen.append((BR.B.FP['on'],chunk169.CK['w']));d170.TC.clear();d170.TC.update({q:1 if BR.B.FP['on'] else -(-L//128) for q in range(24)})
    def cmpstub(GS,s,q,*a):
        md=a[7]['mode'];C.CS.setdefault(q,(None,z(N,32,5)))[1][md>=2,:,0]+=1
        if q==7:      # what the step reads: FP16 values in the rows whose state is precise
            for r in range(N):
                if int(md[r])==0:
                    x=a[7]['f32'][r];e=torch.equal(x.half().float(),x)
                    if sl.items[r] is None: SL['ended']+=not e      # a row that has ended is read by nobody
                    else: SL['n']+=1;SL['ok']&=e
            a[7]['f32'].mul_(1.0001)
        if q==23: d170.TT.add_(1)
    class Eng:
        _target=staticmethod(lambda n:128*tgt(n))
        def attend(s,module,x): return x
        def step(s,sl_,toks,m=None):
            for q in range(24): R.ls126.step_ls(nop,None,q,*[None]*5,torch.zeros(N*32,128),lay[q],st[q],None,True,N,32,16,128,128,8,4,{},{})
            for i in att:
                for r in range(N): lys[i].wk[r][:,sl_.lens[r]%256]=bf(noise[int(sl_.lens[r])%997]);lys[i].wv[r][:,sl_.lens[r]%256]=bf(noise[int(sl_.lens[r])%991])
                s.attend(types.SimpleNamespace(layer_idx=i),torch.ones(N,8))
            for r in range(N): sl_.lens[r]+=sl_.items[r] is not None
            EF.EngineF._pack_rows(s,sl_);return torch.zeros(N,50)
    SL=dict(ok=True,n=0,ended=0);noise=torch.randn(997,4,256,generator=g);eng=Eng();vars(eng).update(state_store=ss,dev=cp,prefill=pf,att=att,nkv=4,hd=256,graph_info=dict(failed=None,replays=1),specs_of=lambda L:S8.specs_static(att,[3]*8,[3]*8));EF.EngineF._pack_rows=lambda s,sl_:P.EngineArena._pack_rows(s,sl_)
    BN.EI.build=lambda *a,**k:(eng,None);C.step_cmp=cmpstub;R.ls126.lay32=lambda L,d,m:(types.SimpleNamespace(xcls=None),d)
    def loop():
        e,_=BN.EI.build()
        for r,x in enumerate(rows):
            L=len(x['prompt_ids']);e.prefill(list(x['prompt_ids']));sp_=e.specs_of(L);t=e._target(L);sl.rows[r]={i:[P.stages_of(sp_[i],Tc)[0],[],0] for i in att};d170.TT[r]=d170.TC[0];sl.lens[r]=L;sl.done[r]=t;sl.items[r]=dict(x=x,_gen=[(x['hist'] or [0])[0]])
            for i in att:
                wk,wv,_=sl.rows[r][i][0][0]
                if t: lys[i].put(r,'K',wk,Tc,bf(torch.randn(4,t,256,generator=g)),0);lys[i].put(r,'V',wv,Tc,bf(torch.randn(4,t,256,generator=g)),0)
            for q in range(24): st[q]['f32'][r]=noise[:16].reshape(-1)[:16384].view(128,128)*(1+.1*q)+torch.randn(32,128,128,generator=torch.Generator().manual_seed(q))
        while any(sl.items):
            td=[(r,a) for r,it in enumerate(sl.items) if it for t,a in it['x']['sched'] if t==len(it['_gen'])]
            if td: BR.apply185(e,sl,td,None,None)
            e.step(sl,None,N)
            for r,it in enumerate(sl.items):
                if it: it['_gen'].append(0); sl.items[r]=it if len(it['_gen'])<it['x']['n_end'] else None
    out=tmp+'/o';BR.main=loop;sys.argv+=['--spec',sp,'--out',out];main();q=np.load(out+'.j107.npz');assert seen==[(x['meta']['j']!='LzO',3) for x in rows] and SL['ok'] and SL['n']>1000,(seen,SL)
    import mk107 as MK;print('[cpu] glue:',MK.check(q,rows),'; precise states read as FP16 values',SL['n'],'times in live rows, all exact; not rounded in ended rows',SL['ended'],'\n[cpu] ALL PASS')
if __name__=='__main__': (cpu(),glue()) if CPUT else main()
