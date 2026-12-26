"""joint123.py = joint115b.py + rule LzD + rows with the exact state (step 123).
  LzD  LzO until every stored block is signed 2 bit and a new one does not fit under the row's cap M; then the OLDEST block written after the prompt's blocks (= blocks holding any prompt token, ceil(prompt / 128) of them) is dropped for good in all 8 attention layers.
       The new block takes the dropped one's place in the second arena (Row.slot: place -> block), so the dropped keys are no longer in any softmax (= a mask of -inf, not zeros); nothing else moves. Row.a counts the leading blocks that left the 3-bit arena, dropped ones included; J.a2 = tokens in the second arena, J.dr = dropped tokens. No drop = joint115b.py bit for bit.
  exact state: rows with meta.x = 1, sched ['exact']: FP32 state from the first prompt token as joint107.py (replay104.exact, br184b.FP). The KV schedule and the ledger are charged spec 'ledger_state' bytes (the 7 MB plan's), NOT what the state takes: such rows are OVER THE CAP (told in the log, OUT.j107.npz 'exact', 'real').
  OUT.j107.npz also: nd [row, cached tokens] dropped blocks, fdrop first drop, n2 = 2-bit blocks still stored.
  J115_CHK=1 adds, at every drop (row 0 always, without the dense reference): every kept block of the second arena unchanged in its bytes, the dropped one gone from it, dense reference over ALL blocks with the dropped ones (copies) at -inf: their mass is 0; the same reference without the mask must differ.
joint115b.py = joint115.py that also takes HX1017 with its own fitted constants. joint115.py = joint114.py ('gen' mode, state under the plan from the first prompt token) with a stronger 2-bit KV code: KVarN after a random sign pattern of the channels, one a block of 128 tokens (experiments/E-0195/code/kvarn.py `signed`, imported, source hash pinned).
  SPs  every stored block signed 2 bit from the first token; the prompt's own attention reads the prompt blocks in the same code
  LzO  (KB's rule) prompt and new blocks 3-bit KIVI; the OLDEST 3-bit block (8 attention layers, K and V) goes to signed 2 bit only when a new one does not fit
Key of a pattern = (group, layer, 'K' | 'V', block number): nothing is stored, a rerun repeats it.
FROM 3 BIT the stored values are signed, coded, and each row (K channel, V token) gets the slope of the new on the old values set to 1 inside the KVarN format (row scale and row offset; E-0195 drv3.slope1f, no byte): the twin of joint114's 'gain'. Spec key cvt = 'plain' leaves that out. A block that enters at 2 bit
is coded from the exact window by `signed` itself. drv3's pair merge (4 -> 3 bit) does not apply: after the signs the 3-bit levels are mixed over the channels, there is no grid to merge.
STORAGE. The packed kernels hold one scale and offset for 128 values of one role and read a block with the rotated query as it is; KVarN needs row scale, row offset AND column scale, and the signs need another query rotation for every block. So a signed block is FAKE-QUANTISED: its decoded values lie in a second arena in BF16.
The LEDGER charges the true bytes, B2 = 598,016 a block: 2-bit codes 524,288 + FP16 scales 73,728 (K 2 x 256 + 128, V 2 x 128 + 256 a head). MEMORY IS THEREFORE A FORMULA, not a measurement.
Blocks at 2 bit are always the oldest a: second arena [0, 128 a); the 3-bit arena holds the others from its slot 0 on, moved down when a grows. One layer = the engine's split kernel on each arena, its ring kernel, its merge kernel; the two sums are joined by their softmax masses. With a = 0 the numbers are joint114's bit for bit.
CHECKS (J115_CHK=1 every event, else row 0): stored signed blocks against kvarn.signed; 3-bit bytes unmoved; attention against a dense reference and, for rows without 2-bit blocks, against the engine's function (equal); OUT.j107.npz as joint107.
usage: joint123.py --spec S --out O  |  joint123.py cpu123 (needs specs/s123.json)"""
import os,sys,json,types,hashlib,inspect,zlib,importlib.util,numpy as np
CPUT=sys.argv[1:]==['cpu123']
if CPUT: sys.argv=sys.argv[:1];os.environ['E93_MF']='6'
D0=os.path.dirname(os.path.abspath(__file__));sys.path[:]=[p for p in sys.path if os.path.abspath(p or '.')!=D0]
import torch
import score98 as S8     # the engine's; E-0194/code has a scorer of the same name, so it is loaded before this folder is on the path
assert hasattr(S8,'stage_of'),S8.__file__
sys.path.append(D0)
import replay104 as R
import engine98f as EF,engine98i as EI,engine93hq as Q,packed98 as P,chunk169,attn126c as AC,engine98t as ET,engine98j as EJ
C,BN,BR,T,d170=R.C,R.BN,R.BR,R.T,R.d170
_s=importlib.util.spec_from_file_location('kvarn195',os.path.join(D0,'..','..','E-0195','code','kvarn.py'));kvarn=importlib.util.module_from_spec(_s);_s.loader.exec_module(kvarn)
KSHA=hashlib.sha256(''.join(inspect.getsource(f) for f in(kvarn.imb,kvarn.varn,kvarn.codec,kvarn.signed)).encode()).hexdigest()[:16];PIN='ff3d8756cefc06fd';assert KSHA==PIN,('E-0195/code/kvarn.py was edited',KSHA)
SPEC=json.load(open(os.path.join(R.SD,'s123.json') if CPUT else sys.argv[sys.argv.index('--spec')+1]))
WIN,B3=8388608,851968;D,H,BF=256,4,torch.bfloat16
B2=8*sum(H*(D*128*2//8+2*x) for x in(2*D+128,2*128+D));assert B2==598016      # K: rows = channels, V: rows = tokens
PB=SPEC['pb'];CVT=SPEC.get('cvt','slope');CHK=os.environ.get('J115_CHK')=='1';ARMS=('SPs','LzO','LzD');LS=SPEC.get('ledger_state',PB);XB,XF=25165824,50331648      # bytes the ledger charges for the state; the exact state at FP16, at FP32
tgt=lambda n:(n-128)//128 if n>128 else 0
class Row:
    """ledger of one row: b = width of every block (0 = dropped), a = number of leading blocks that are 2 bit or dropped, slot = block at each place of the second arena, np = blocks with prompt tokens"""
    def __init__(s,j,nb,M,p=0): s.j,s.M,s.np=j,M,-(-p//128);s.b=[2 if j=='SPs' else 3]*nb;s.a=nb if j=='SPs' else 0;s.slot=list(range(s.a));s.nd=0;s.first=s.fd=None;s.mx=s.now()
    def now(s): return LS+WIN+sum({3:B3,2:B2,0:0}[w] for w in s.b)
    def add(s,k,n):
        """-> blocks dropped now"""
        s.b+=[2 if s.j=='SPs' else 3]*k;q=[]
        if s.j=='SPs': s.slot+=range(s.a,s.a+k);s.a+=k
        while s.j!='SPs' and s.now()>s.M:
            if s.a<len(s.b): s.b[s.a]=2;s.slot.append(s.a);s.a+=1;continue
            assert s.j=='LzD',('does not fit',n,s.now(),s.M);z=next((i for i in range(s.np,len(s.b)-1) if s.b[i]),None);assert z is not None and not q and k==1,('nothing to drop',n,s.now(),s.M)
            s.b[z]=0;s.slot[s.slot.index(z)]=s.slot[-1];s.slot.pop();s.nd+=1;q.append(z);s.fd=s.fd or n
        if s.a and s.first is None: s.first=n
        return q
# ---------------------------------------------------------------- code
def signs(key,dev): return (torch.randint(0,2,(1,1,1,D),generator=torch.Generator().manual_seed(zlib.crc32(repr(key).encode())))*2-1).float().to(dev)      # = kvarn.signed's
def slope1f(x,role):
    """E-0195 drv3.slope1f: KVarN of stored values, row scale and offset changed so that the slope of each row on what was stored is 1"""
    h,n,D=x.shape;t=x.float().reshape(-1,128,D);t=t.transpose(1,2) if role=='K' else t;b,sc,sr=kvarn.varn(t);lo,hi=b.amin(2,keepdim=True),b.amax(2,keepdim=True)
    s=((hi-lo)/3).clamp_min(1e-10);q=((b-lo)/s).round().clamp(0,3);f=lambda z:z.half().float();c=f(sc);u=q*(s*sr)+lo*sr;m=u.mean(2,keepdim=True);ct=lambda z:z-z.mean(2,keepdim=True);T=ct(t);g=lambda z:(ct(z)*T).sum(2,keepdim=True)
    a=((g(t)-g(m*c))/g((u-m)*c).clamp_min(1e-10)).clamp(.5,2.);y=(q*f(a*s*sr)+f(a*lo*sr+(1-a)*m))*c;return (y.transpose(1,2) if role=='K' else y).reshape(h,n,D).to(x.dtype)
def enc(X,role,keys,f=None):
    """X [units, heads, 128, D], one key a unit -> values of the signed code, BF16; f = kvarn.codec: kvarn.signed for all units at once"""
    u,h=X.shape[:2];hm=EF.HP.hadamard(D,X.device).float();d=torch.cat([signs(k,X.device) for k in keys]);r=lambda x:((x.float()@hm)*d)@hm;return r((f or kvarn.codec)(r(X).reshape(u*h,128,D),role).reshape(u,h,128,D)).to(BF)
def direct(X,role,keys):
    y=torch.cat([kvarn.signed(x,role,key=k)[None] for x,k in zip(X.to(BF),keys)]);kvarn.ONE.clear();return y
# ---------------------------------------------------------------- the two arenas. [heads, n, D] outside
class J: led={};rows=[];ks=None;by=None;n2=None;bad=[];chk=0;last={};ov={};a2=None;dr=None;nd=None;ex=[];gone={};nkd=0;T2=0;cur=None;sg=0;arg={};ck={};nk=0
key=lambda r,li,role,b:(J.rows[r]['group'],li,role,b)
def ova(li,role): x=J.ov[li]['KV'.index(role)];return x.view(BF).view(x.shape[0],H,*((D,J.T2) if role=='K' else (J.T2,D)))
def oput(li,r,role,b,Y): x=ova(li,role)[r];s=slice(b*128,b*128+Y.shape[1]);x[(slice(None),slice(None),s) if role=='K' else (slice(None),s)]=Y.transpose(1,2) if role=='K' else Y
def oget(li,r,role,a,b): x=ova(li,role)[r];s=slice(a*128,b*128);return x[:,:,s].transpose(1,2) if role=='K' else x[:,s]
def view(Ly,r,role,a,b):
    """codes, max, min of slots [a, b) as views of the 3-bit arena"""
    c,mx,mn=Ly.view(r,role,3,Ly.Tcap);return (c[:,:,a*12:b*12],mx[:,:,a:b],mn[:,:,a:b]) if role=='K' else (c[:,a*128:b*128],mx[:,a*128:b*128],mn[:,a*128:b*128])
def get3(Ly,r,role,a,b):
    if a==b: return torch.zeros(H,0,D,dtype=BF,device=Ly.wk.device)
    c,mx,mn=view(Ly,r,role,a,b);x=Q.qunpack(c.contiguous(),mx.contiguous(),mn.contiguous(),3);return x.transpose(1,2) if role=='K' else x
def tally(n,e,ok=None):
    k=J.ck.setdefault(n,[0,0.,0]);k[0]+=1;k[1]=max(k[1],float(e));k[2]+=bool(ok)
rel=lambda x,y:(x.float()-y.float()).norm()/y.float().norm().clamp_min(1e-30)
def write(att,r,role,b,X,chk,what,at=None):
    """X [layers, heads, 128 n, D] exact -> blocks b .. of the second arena (from place at on; None: b), coded by kvarn.signed"""
    at=b if at is None else at;n=X.shape[2]//128;U=X.reshape(len(att),H,n,128,D).transpose(1,2).flatten(0,1);ks=[key(r,i,role,b+q) for i in att for q in range(n)];Y=enc(U,role,ks).reshape(len(att),n,H,128,D)
    for z,i in enumerate(att): oput(i,r,role,at,Y[z].transpose(0,1).flatten(1,2))
    if chk:
        W=direct(U,role,ks);G=torch.cat([oget(i,r,role,at+q,at+q+1)[None] for i in att for q in range(n)]);e=rel(G,W);tally(f'{what} {role}: stored = kvarn.signed of the exact block',e,torch.equal(G,W));tally(f'{what} {role}: error of the code against the exact block',rel(G,U))
        if not e<.02: J.bad.append(('signed code',what,r,role,b,float(e)))
def lower(s,sl,r,a0,a1,off,chk):
    """blocks [a0, a1), 3 bit at slots a0 - off .., to signed 2 bit"""
    n=a1-a0
    for z,role in enumerate('KV'):
        X=torch.stack([get3(sl.cache.layers[i],r,role,a0-off,a1-off) for i in s.att]).reshape(len(s.att),H,n,128,D).transpose(1,2).flatten(0,1);ks=[key(r,i,role,a0+q) for i in s.att for q in range(n)];Y=enc(X,role,ks,slope1f if CVT=='slope' else None)
        for q,i in enumerate(s.att): oput(i,r,role,a0,Y[q*n:q*n+n].transpose(0,1).flatten(1,2))
        ax=2 if role=='K' else 3;c=lambda x:x.float()-x.float().mean(ax,keepdim=True);o=lambda y:torch.stack([(y.float()-X.float()).square().sum(),(c(y)*c(X)).sum(),c(X).square().sum()]);J.ks[r,z,0]+=o(Y)
        if chk:
            W=direct(X,role,ks);J.ks[r,z,1]+=o(W);G=torch.cat([oget(i,r,role,a0+q,a0+q+1)[None] for i in s.att for q in range(n)]);tally(f'3 -> 2 bit {role}: stored = coded values',rel(G,Y),torch.equal(G,Y));tally(f'3 -> 2 bit {role}: distance from kvarn.signed of the same values (slope one)',rel(G,W))
            if not torch.equal(G,Y): J.bad.append(('3 -> 2 bit',r,role,a0))
def pack3(s,sl,r,n0,n1,a0,a1,chk):
    """after the engine wrote new blocks at their own numbers: blocks a1 .. n1 to slots 0 .. ; before, an old block was at its number - a0"""
    sg=[(x,y,z) for x,y,z in((a1-a0,n0-a0,0),(max(n0,a1),n1,max(n0,a1)-a1)) if y>x and x!=z];m=n1-a1      # slots [x, y) -> z ..
    if not sg: return
    for i in s.att:
        Ly=sl.cache.layers[i]
        for role in 'KV':
            old=[u.clone() for u in view(Ly,r,role,a1-a0,n0-a0)] if chk and n0>a1 else None
            for x,y,z in sg:
                for u,v in zip(view(Ly,r,role,z,z+y-x),[u.clone() for u in view(Ly,r,role,x,y)]): u.copy_(v)
            if old:
                ok=all(torch.equal(u,v) for u,v in zip(old,view(Ly,r,role,0,n0-a1)));tally('older 3-bit blocks after the move = before, bytes',0,ok);ok or J.bad.append(('3-bit bytes moved',r,i,role,n1))
            if chk:      # the newest block against the 3-bit code of the exact window
                p=torch.arange(n1*128-128,n1*128,device=s.dev)%EF.W;X=(Ly.wk if role=='K' else Ly.wv)[r][:,p];w=Q.qpack((X.transpose(1,2) if role=='K' else X).contiguous(),3);g=view(Ly,r,role,m-1,m);ok=all(torch.equal(x.contiguous().reshape(-1),y.reshape(-1)) for x,y in zip(g,w));tally('newest 3-bit block after the move = its code, bytes',0,ok)
                if not ok: J.bad.append(('3-bit bytes',r,i,role,n1))
# ---------------------------------------------------------------- attention = attn126c.attend_arena_c on both arenas
def k_split(qf,ak,av,meta,done,MO,LO,OO,sc,nst,nsp): AC.mod().attn_split_launch(qf,ak.view(torch.int32),av.view(torch.int32),meta,torch.empty(0,dtype=torch.int32,device=qf.device),done,MO,LO,OO,ak.shape[1]//4,av.shape[1]//4,float(sc),*[float(EF._INV[b]) for b in(2,3,4,8)],nst,H,nsp,AC.NWARP)
def k_ring(qf,Ly,done,lens,MO,LO,OO,sc,nsp,nst,nrp): ET._attn_ring_t[(qf.shape[0]*H,nrp)](qf,Ly.wk,Ly.wv,done,lens,MO,LO,OO,float(sc),nsp,nst,NKV=H,D=D,R=4,RP=16,BT=32,WR=EF.W,PART=EJ.RING_PART,PREC=ET.PREC,num_warps=4,num_stages=1,enable_fp_fusion=False)
def k_merge(MO,LO,OO,done,out,nsp,nst,nrp,SPL): EJ._attn_merge_j[(out.shape[0]*H,)](MO,LO,OO,done,out,nsp,nst,NRP=nrp,NKV=H,D=D,R=4,RP=16,SPL=SPL,num_warps=4,enable_fp_fusion=False)
KN=dict(split=k_split,ring=k_ring,merge=k_merge)
def attend(qr,Ly,meta,done,lens,sc,nsp_in):
    N,Hh,_=qr.shape;dev=qr.device;assert (Hh,_,Ly.nkv,EJ.KVG,Ly.wk.shape[2])==(16,D,H,128,256) and getattr(Ly,'ph',None) is None;J.arg[Ly.li]=(sc,nsp_in);SPL=512*AC.NWARP;nsp=(nsp_in*EF.SPLIT+SPL-1)//SPL;nrp=EF.W//EJ.RING_PART;nst=nsp+nrp;qf=qr.contiguous()
    a2=torch.minimum(J.a2[:N],done);d3=(done-a2-J.dr[:N]).clamp_min(0);new=lambda k,*s:torch.empty(N*H*k*16,*s,device=dev,dtype=torch.float32);MO,LO,OO=new(nst),new(nst),new(nst,D);KN['split'](qf,Ly.ak,Ly.av,meta,d3,MO,LO,OO,sc,nst,nsp);KN['ring'](qf,Ly,done,lens,MO,LO,OO,sc,nsp,nst,nrp);out=torch.empty(N,Hh,D,device=dev,dtype=torch.float32);KN['merge'](MO,LO,OO,d3,out,nsp,nst,nrp,SPL)
    ns2=(J.T2+SPL-1)//SPL;M2,L2,O2=new(ns2),new(ns2),new(ns2,D);k2,v2=J.ov[Ly.li];KN['split'](qf,k2[:N],v2[:N],J.meta2[:N],a2,M2,L2,O2,sc,ns2,ns2)      # a part past the end is not written: masked below
    at=torch.arange(nst,device=dev);ok=lambda d,k:(at[:k][None]*SPL<d[:,None]).repeat_interleave(H,0)[...,None];v=ok(d3,nst)|(at>=nsp)[None,:,None];w=ok(a2,ns2);f=lambda x,k:x.view(N*H,k,16,*x.shape[1:])[:,:,:4]
    inf=float('-inf');m=torch.where(v,f(MO,nst),inf);n=torch.where(w,f(M2,ns2),inf);X=torch.maximum(m.amax(1),n.amax(1));l3=((m-X[:,None]).exp()*torch.where(v,f(LO,nst),0.)).sum(1);e=(n-X[:,None]).exp();l2=(e*torch.where(w,f(L2,ns2),0.)).sum(1);o2=(e[...,None]*torch.where(w[...,None],f(O2,ns2),0.)).sum(1)
    y=(out.view(N*H,4,D)*l3[...,None]+o2)/(l3+l2)[...,None];return torch.where((a2>0)[:,None,None],y.reshape(N,Hh,D),out)
def kcheck(s,sl):
    """the kernels on what is stored now, queries = the last keys of the window with noise: against a dense softmax in torch, and rows without 2-bit blocks against the engine's own function"""
    N=len(sl.items);live=[r for r in range(N) if sl.items[r] is not None];n=[int(sl.lens[r]) if sl.items[r] is not None else 0 for r in range(N)];t=lambda x:torch.tensor(x,device=s.dev);done=t([sl.done.get(r,0) if n[r] else 0 for r in range(N)]);lens=t([max(0,x-1) for x in n]);g=torch.Generator(device=s.dev).manual_seed(115)
    for a,i in enumerate(s.att):
        Ly=sl.cache.layers[i];sc,nsp=J.arg[i];q=torch.stack([Ly.wk[r][:,[(n[r]-1-k)%EF.W for k in range(4)]].float().reshape(16,D) for r in range(N)]);q=q+q.std((1,2),keepdim=True)*.3*torch.randn(q.shape,generator=g,device=s.dev);meta=sl.meta_h[a].to(s.dev);o=attend(q,Ly,meta,done,lens,sc,nsp);z=[r for r in live if int(J.a2[r])==0]
        if z: ok=torch.equal(J.f0(q,Ly,meta,done,lens,sc,nsp)[z],o[z]);tally('attention of rows without a 2-bit block = the engine, bits',0,ok);ok or J.bad.append(('attention without 2-bit blocks',i,z))
        for r in live:
            d,b,u=int(done[r])//128,int(J.a2[r])//128,int(J.dr[r])//128;p=torch.arange(d*128,n[r],device=s.dev)%EF.W;k,v=(torch.cat([oget(i,r,ro,0,b).float(),get3(Ly,r,ro,0,d-b-u).float(),w[r][:,p].float()],1) for ro,w in(('K',Ly.wk),('V',Ly.wv)));y=(torch.softmax(q[r].view(H,4,D)@k.transpose(1,2)*sc,-1)@v).reshape(16,D);e=rel(o[r],y);tally('attention against dense torch, rows '+('with' if b else 'without')+' 2-bit blocks',e)
            if not e<.02: J.bad.append(('attention',i,r,float(e)))
            if u:      # all blocks in the order of the text, dropped ones from their copies
                L=J.led[r];pl={b_:z_ for z_,b_ in enumerate(L.slot)};assert u==L.nd and d==len(L.b)==L.a;k,v=(torch.cat([(J.gone[r,b_][i,ro] if L.b[b_]==0 else oget(i,r,ro,pl[b_],pl[b_]+1)).float() for b_ in range(d)]+[w[r][:,p].float()],1) for ro,w in(('K',Ly.wk),('V',Ly.wv)));m=torch.tensor([L.b[b_]==0 for b_ in range(d)],device=s.dev).repeat_interleave(128);m=torch.cat([m,torch.zeros(len(p),dtype=torch.bool,device=s.dev)]);l=q[r].view(H,4,D)@k.transpose(1,2)*sc;w=torch.softmax(l.masked_fill(m,float('-inf')),-1);y=(w@v).reshape(16,D);e=rel(o[r],y);g0=float(w[...,m].sum());f=torch.softmax(l,-1)
                tally('attention against dense torch over all blocks, dropped ones at -inf',e);tally('mass on dropped tokens in it = 0',g0,g0==0);tally('(must be large) the same without the mask',rel(o[r],(f@v).reshape(16,D)));tally('(for scale) mass the dropped tokens would have',f[...,m].sum(-1).max())
                if not(e<.02 and g0==0): J.bad.append(('attention, dropped blocks',i,r,float(e),g0))
# ---------------------------------------------------------------- driver
def sdpa(prev):
    def fn(module,q,k,v,mask,scaling=None,**kw):
        """chunk169's prompt attention; for an SPs row its codec calls (K, then V) go to the signed code"""
        if J.cur is None or q.shape[2]<=1: return prev(module,q,k,v,mask,scaling=scaling,**kw)
        r,li,ro,f=J.cur,module.layer_idx,iter('KV'),(Q.qpack,Q.qunpack)
        def qp(x,w):
            role=next(ro);X=x.transpose(1,2) if role=='K' else x;n=X.shape[1]//128;assert X.shape==(H,n*128,D);y=enc(X.reshape(H,n,128,D).transpose(0,1),role,[key(r,li,role,b) for b in range(n)]).transpose(0,1).flatten(1,2);J.sg+=1;return y.transpose(1,2) if role=='K' else y,None,None
        Q.qpack,Q.qunpack=qp,lambda c,mx,mn,w:c
        try: return prev(module,q,k,v,mask,scaling=scaling,**kw)
        finally: Q.qpack,Q.qunpack=f
    return fn
def install(rows):
    R.inst0();R.ls126.step_ls=C.step_cmp;b0,P0,pa0=EI.build,EF.EngineF._pack_rows,P.ArenaLayer.put_all;J.f0=EI.attend_arena_i;assert CPUT or J.f0 is AC.attend_arena_c;N=len(rows);j=[x['meta']['j'] for x in rows];plen=[len(x['prompt_ids']) for x in rows];J.rows=rows;J.ex=ex=T.ex=[bool(x['meta'].get('x')) for x in rows];assert set(j)<=set(ARMS) and all(x['sched']==[[1,['exact' if e else 'rsr']]] for x,e in zip(rows,ex)) and (not any(ex) or 'ledger_state' in SPEC) and LS==PB;ap0=BR.apply185;M=[x['meta']['M'] for x in rows]
    def apply(eng,sl,todo,rid2row,hook):
        for r,a in todo:
            assert a==['exact' if ex[r] else 'rsr'] and len(sl.items[r]['_gen'])==1,(r,a)
            if ex[r]: R.exact(sl.state['S'],r)
        rs=[(r,a) for r,a in todo if not ex[r]]
        if rs: ap0(eng,sl,rs,rid2row,hook)
    BR.apply185=apply
    def put_all(s,r,role,w,Tc,X):      # join: the prompt's blocks
        if j[r]!='SPs': return pa0(s,r,role,w,Tc,X)
        assert w==3 and not J.led;write([s.li],r,role,0,X[None],CHK or r==0,'prompt')
    def pack(s,sl):
        ev={}
        for r,L in J.led.items():
            if sl.items[r] is None: continue
            n=int(sl.lens[r]);t,d0=s._target(n),sl.done.get(r,0)
            if t>d0:
                n0,a0=len(L.b),L.a;assert (t-d0)%128==0 and d0==128*n0,(r,n,t,d0,n0);q=L.add((t-d0)//128,n);ev[r]=(n0,len(L.b),a0,L.a,q);assert L.a==a0 or a0>=n0 or L.nd==len(q)      # 3 -> 2 bit only before the first drop: place = number
                if L.a>a0<n0: lower(s,sl,r,a0,min(L.a,n0),a0,CHK or r==0)
        P0(s,sl)
        for r,(n0,n1,a0,a1,dq) in ev.items():
            k=max(a0,n0);L=J.led[r];c=dq and (CHK or r==0)
            if a1>k: at=L.slot.index(k);assert L.slot[at:at+a1-k]==list(range(k,a1))
            if c:      # places before the new block goes in; the dropped block's copy
                u=len(L.slot);old={(i,ro):oget(i,r,ro,0,u).clone() for i in s.att for ro in 'KV'}
                if CHK: J.gone[r,dq[0]]={z:x[:,at*128:at*128+128].clone() for z,x in old.items()}
            if a1>k:
                p=torch.arange(k*128,a1*128,device=s.dev)%EF.W
                for role,w in(('K','wk'),('V','wv')): write(s.att,r,role,k,torch.stack([getattr(sl.cache.layers[i],w)[r][:,p] for i in s.att]),CHK or r==0,'window',at)
            if c:
                m=torch.ones(128*u,dtype=torch.bool,device=s.dev);m[at*128:at*128+128]=False;ok=len(dq)==1 and a1==n1
                for (i,ro),x in old.items(): y=oget(i,r,ro,0,u);z=torch.equal(x[:,m],y[:,m]) and not (x[:,~m]==y[:,~m]).all();tally('kept blocks at a drop = before, bytes; the dropped one gone',0,z);ok&=z
                ok or J.bad.append(('kept blocks at a drop',r,n1,dq))
            if a1<n1 and a1: pack3(s,sl,r,n0,n1,a0,a1,CHK)
            J.a2[r]=128*len(L.slot);J.dr[r]=128*L.nd;u=len(L.slot)
            if L.first and (CHK or n1%16==0):      # what is stored against the ledger
                J.chk+=1;ok=all(int(d['mode'][r])==(0 if ex[r] else 2) for d in sl.state['S'].values()) and all(int(sl.done[r])==128*n1 and sl.rows[r][i][0][0][:2]==(3,3) for i in s.att)
                for i in s.att:
                    for role in 'KV':
                        x=oget(i,r,role,0,u).float();ok&=bool((x.reshape(H,u,-1).abs().amax((0,2))>0).all()) and not bool(oget(i,r,role,u,J.T2//128).any())
                        if a1<n1: c,mx,_=view(sl.cache.layers[i],r,role,0,n1-a1);c=Q.unpack3_codes(c.contiguous()).reshape(H,-1,n1-a1,128) if role=='K' else Q.unpack3_codes(c.contiguous()).reshape(H,n1-a1,-1);ok&=bool(((c.amax((0,1,3)) if role=='K' else c.amax((0,2)))>3).all())
                if not ok: J.bad.append(('stored blocks',r,n1,a1))
        for r,L in J.led.items():
            if sl.items[r] is None: continue
            n=int(sl.lens[r]);b=L.now();L.mx=max(L.mx,b);J.by[r,n]=b;J.n2[r,n]=len(L.slot);J.nd[r,n]=L.nd;assert len(L.slot)+L.nd==L.a;J.last[r]=n
            if b>M[r]: J.bad.append(('over M',r,n,b,M[r]))
        dn=any(e[4] for e in ev.values())
        if ev and CHK and (J.nk<40 or dn and J.nkd<60) and J.arg: J.nk+=1;J.nkd+=dn;kcheck(s,sl)
    def build(*a,**k):
        eng,ctx=b0(*a,**k);T.eng=eng;dev=eng.dev;A=len(eng.att);HB=lambda b:b*2048+256+(1024 if b==2 else 256);bits=[int(b) for q in range(24) for b in eng.state_store.lay[q].bits];assert sum(map(HB,bits))+8*264*768+96==(6997856 if SPEC['plan']=='I7' else PB),'plan bytes'
        assert (A,eng.nkv,eng.hd)==(8,H,D) and 2*A*H*P.part_bytes(3,128,D)==B3 and 2*A*H*EF.W*D*2==WIN and all(eng._target(n)==128*tgt(n) for n in(100,128,129,255,256,257,1000)),'KV bytes'
        end=max(p+x['n_end'] for p,x in zip(plen,rows))+1;J.by=np.zeros((N,end),np.int64);J.n2=np.zeros((N,end),np.int16);J.nd=np.zeros((N,end),np.int16);J.ks=torch.zeros(N,2,2,3,device=dev,dtype=torch.float64)
        J.T2=P.up(128*max(tgt(end),1),1024);J.ov={i:tuple(torch.zeros(EF.MF,H*D*J.T2*2,dtype=torch.uint8,device=dev) for _ in 'KV') for i in eng.att};J.a2=torch.zeros(EF.MF,dtype=torch.long,device=dev);J.dr=torch.zeros_like(J.a2);J.meta2=torch.tensor([[16,16,J.T2]]*EF.MF,dtype=torch.int32,device=dev);print(f'[j107] second arena: BF16, {J.T2} tokens a row, {EF.MF*16*2*H*D*J.T2/2**30:.1f} GiB (true bytes are in the ledger)',flush=True);c=[0];any(ex) and print(f'[j107] OVER THE CAP: {sum(ex)} of {N} rows hold the EXACT state (FP32 here; {XB} B at FP16, {XF} B at FP32); ledger and KV schedule charge {LS} B for it. Room only, not an arm inside the cap',flush=True);pf,st=eng.prefill,eng.step
        if not CPUT: from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as AF;AF['sdpa']=sdpa(AF['sdpa'])
        def prefill(ids,*b,**q):
            r=c[0];c[0]+=1;assert list(ids)==rows[r]['prompt_ids'] and chunk169.CK['w']==3;J.cur=r if j[r]=='SPs' else None;J.sg=0;BR.B.FP['on']=ex[r]
            try: out=pf(ids,*b,**q)
            finally: J.cur=None;BR.B.FP['on']=False
            assert CPUT or J.sg==(16 if j[r]=='SPs' and (len(ids)-1)//128>1 else 0),('codec calls of the prompt',J.sg);e=-(-len(ids)//128);want=1 if ex[r] else e;assert len(d170.TC)==24 and set(d170.TC.values())=={want},('encodes of the prompt',d170.TC,want);d170.TC.update({q:e for q in d170.TC});return out
        def step(sl,toks,m=None):
            if not J.led:
                for r in range(N):
                    L=J.led[r]=Row(j[r],sl.done[r]//128,M[r],plen[r]);J.a2[r]=128*L.a;L.first=plen[r] if L.a else None;assert sl.done[r]==128*tgt(plen[r]) and all(sl.rows[r][i][0][0][:2]==(3,3) for i in eng.att)
                    if L.now()>M[r]: J.bad.append(('the prompt does not fit',r))
            return st(sl,toks,m)
        eng.prefill,eng.step=prefill,step;return eng,ctx
    EI.build,EF.EngineF._pack_rows,P.ArenaLayer.put_all,EI.attend_arena_i=build,pack,put_all,attend
def finish(out):
    C.finish(out);rows=J.rows;N=len(rows);bad=J.bad;j=[x['meta']['j'] for x in rows];p=[len(x['prompt_ids']) for x in rows];g=T.eng.graph_info;L=[J.led[r] for r in range(N)];first=np.array([l.first or -1 for l in L]);la=np.array([J.last.get(r,p[r]) for r in range(N)]);M=np.array([l.M for l in L]);mx=np.array([l.mx for l in L]);w=torch.stack([C.CS[q][1][...,0] for q in range(24)],1).cpu().numpy();ks=J.ks.cpu().numpy()
    if '--no-graph' not in sys.argv and not(g['failed'] is None and g['replays']>0): bad.append(('graph',g))
    for r in range(N):
        n=0 if J.ex[r] else la[r]-p[r]
        if not (w[r]==n).all(): bad.append(('codec writes',rows[r]['rid'],n,w[r].min(),w[r].max()))
        if mx[r]>M[r]: bad.append(('over M',rows[r]['rid'],mx[r],M[r]))
    f=lambda x:(lambda x:f'{int(np.median(x))} [{x.min()}, {x.max()}]' if len(x) else 'never')(np.array([v for v in x if v>=0]))
    for a in dict.fromkeys(j):
        i=[r for r in range(N) if j[r]==a];k=ks[i].sum(0);q=lambda z,c:f'relative squared error {k[z,c,0]/k[z,c,2]:.4f} slope {k[z,c,1]/k[z,c,2]:.4f}'
        print(f'[j107] {a}: rows {len(i)}, largest ledger {mx[i].max()} B (budget {M[i].min()} to {M[i].max()}; largest share {(mx[i]/M[i]).max():.4f}), first 2-bit block {f(first[i])}, 2-bit blocks at the end {f([len(L[r].slot) for r in i])} of {f([len(L[r].b) for r in i])}'+(f'; rows with dropped blocks {sum(L[r].nd>0 for r in i)}, dropped a row {f([L[r].nd for r in i])}, first drop {f([L[r].fd or -1 for r in i])}' if a=='LzD' else '')+(lambda x:f'; {len(x)} rows with the exact state: OVER THE CAP, ledger - {LS} + {XB} (FP16) = up to {mx[x].max()-LS+XB} B' if x else '')([r for r in i if J.ex[r]])+(f'; 3 -> signed 2 bit ({CVT}) K {q(0,0)}, V {q(1,0)}'+(f'; the same blocks without slope one (checked rows) K {q(0,1)}, V {q(1,1)}' if k[0,1,2]>0 else '') if k[0,0,2]>0 else ''),flush=True)
    for n,(c,e,o) in sorted(J.ck.items()): print(f'[j107] check {n}: {c} times, largest relative error {e:.2e}'+(f', bit for bit {o}' if '=' in n else ''),flush=True)
    c=lambda n:max([v[1] for k,v in J.ck.items() if n in k] or [0])
    if CHK and any(l.nd for l in L) and not(J.nkd and c('without the mask')>10*c('dropped ones at -inf')): bad.append(('the reference does not see the dropped blocks',J.nkd,c('without the mask')))
    np.savez_compressed(out+'.j107.npz',nd=J.nd,fdrop=[l.fd or -1 for l in L],exact=J.ex,real=[int(m)-LS+XB if e else int(m) for m,e in zip(mx,J.ex)],j=j,rids=[x['rid'] for x in rows],plen=p,M=M,maxb=mx,first=first,state=np.array(p),last=la,ledger=J.by,n2=J.n2,ks=ks,ksha=KSHA,cvt=CVT);print(f'[j107] signed 2-bit code {KSHA}; stored blocks read back {J.chk} times; '+('ALL CHECKS PASS' if not bad else f'FAIL (output written), {len(bad)}: {bad[:6]}'),flush=True);assert not bad
def main():
    out=sys.argv[sys.argv.index('--out')+1];S,rows=SPEC,SPEC['rows'];assert S['mode']=='gen' and C.NAME==S['cmp'] and (S['plan'],S['cmp']) in(('HX1017','HX1017_u2'),('HX1017','P103_HX1017'),('G8','P110_G8'),('I7','P110_I7')) and BN.EI.MF==len(rows) and S['plan'] in('G8','I7','U4S','U6','HX1017') and CVT in('slope','plain'),(C.NAME,BN.EI.MF)
    if '--stat-from' not in sys.argv: sys.argv+=['--stat-from','16']
    BN.install=lambda:install(rows)
    if all(x['meta'].get('x') for x in rows): BN.install();BR.main()      # br190.main sums up its rsr rows: there are none
    else: BN.main()
    finish(out)
# ---------------------------------------------------------------- CPU test
def st_split(qf,ak,av,meta,done,MO,LO,OO,sc,nst,nsp):
    """torch twin of the split kernel; what the kernel leaves unwritten is NaN here"""
    N=qf.shape[0];q=qf.view(N,H,4,D);S=512*AC.NWARP;[x.fill_(float('nan')) for x in(MO,LO,OO)]
    for r in range(N):
        n=int(done[r]);w,_,Tc=map(int,meta[r])
        if n<=0: continue
        if w==16: k,v=ak[r].view(BF)[:H*D*Tc].view(H,D,Tc).transpose(1,2)[:,:n].float(),av[r].view(BF)[:H*D*Tc].view(H,Tc,D)[:,:n].float()
        else: L=types.SimpleNamespace(ak=ak,av=av,nkv=H,D=D,Tcap=Tc);L.view=types.MethodType(P.ArenaLayer.view,L);k,v=(get3(L,r,o,0,n//128).float() for o in 'KV')
        for sp in range(-(-n//S)):
            c=slice(sp*S,min(n,sp*S+S));e=q[r]@k[:,c].transpose(1,2)*sc;m=e.amax(-1);p=(e-m[...,None]).exp()
            for x,y in((MO,m),(LO,p.sum(-1)),(OO,p@v[:,c])): x.view(N,H,nst,16,*x.shape[1:])[r,:,sp,:4]=y
def st_ring(qf,Ly,done,lens,MO,LO,OO,sc,nsp,nst,nrp):
    N=qf.shape[0];q=qf.view(N,H,4,D);W=EF.W//nrp
    for r in range(N):
        for x in range(nrp):
            a0=int(done[r])+x*W;a1=min(int(lens[r])+1,a0+W);z=[y.view(N,H,nst,16,*y.shape[1:])[r,:,nsp+x] for y in(MO,LO,OO)];z[0].fill_(float('-inf'));z[1].zero_();z[2].zero_()
            if a0<a1: p=torch.arange(a0,a1)%EF.W;e=q[r]@Ly.wk[r][:,p].float().transpose(1,2)*sc;m=e.amax(-1);u=(e-m[...,None]).exp();z[0][:,:4],z[1][:,:4],z[2][:,:4]=m,u.sum(-1),u@Ly.wv[r][:,p].float()
def st_merge(MO,LO,OO,done,out,nsp,nst,nrp,SPL):
    N=out.shape[0];m,l,o=(x.view(N,H,nst,16,*x.shape[1:])[:,:,:,:4] for x in(MO,LO,OO))
    for r in range(N): i=[*range(nsp,nst),*range(max(0,-(-int(done[r])//SPL)))];a=(m[r][:,i]-m[r][:,i].amax(1,keepdim=True)).exp();out[r]=((a[...,None]*o[r][:,i]).sum(1)/(a*l[r][:,i]).sum(1)[...,None]).reshape(16,D)
def st_f0(qr,Ly,meta,done,lens,sc,nsp_in):
    """attn126c.attend_arena_c on the twins"""
    SPL=512*AC.NWARP;nsp=(nsp_in*EF.SPLIT+SPL-1)//SPL;nrp=EF.W//EJ.RING_PART;nst=nsp+nrp;N=qr.shape[0];MO,LO=(torch.empty(N*H*nst*16) for _ in'ab');OO=torch.empty(N*H*nst*16,D);st_split(qr,Ly.ak,Ly.av,meta,done,MO,LO,OO,sc,nst,nsp);st_ring(qr,Ly,done,lens,MO,LO,OO,sc,nsp,nst,nrp);out=torch.empty(N,16,D);st_merge(MO,LO,OO,done,out,nsp,nst,nrp,SPL);return out
def data(g,n,h=H): return ((torch.randn(h,n,D,generator=g)*torch.randn(h,1,D,generator=g).mul(.7).exp()*torch.randn(h,n,1,generator=g).mul(.3).exp()+1.5*torch.randn(h,1,D,generator=g))).to(BF)      # channels of unequal size and mean
def cpu():
    torch.set_grad_enabled(False);g=torch.Generator().manual_seed(0);X=data(g,1280);U=X.reshape(H,10,128,D).transpose(0,1);src=open(os.path.join(D0,'..','..','E-0195','code','drv3.py')).read();ns=dict(torch=torch,kvarn=kvarn);exec(src[src.index('def slope1f('):src.index('def regain(')],ns)
    J.rows=[dict(group='t')];assert abs(EF.HP.hadamard(D,X.device)@EF.HP.hadamard(D,X.device)-torch.eye(D)).max()<1e-5
    for role in 'KV':
        ks=[key(0,3,role,b) for b in range(10)];a,b=enc(U,role,ks),direct(U,role,ks);e2=float(rel(a,b));assert e2<2e-3 and torch.equal(a,enc(U,role,ks)) and torch.equal(ns['slope1f'](X.float(),role),slope1f(X.float(),role)),e2;t=lambda x:(x.transpose(1,2) if role=='K' else x).contiguous();k=lambda x,w:t(Q.qunpack(*Q.qpack(t(x),w),w));x3=k(X,3);V=x3.reshape(H,10,128,D).transpose(0,1);ax=2 if role=='K' else 3;c=lambda x:x.float()-x.float().mean(ax,keepdim=True)
        f=lambda y,x:f'{float((y.float()-x.float()).square().sum()/c(x).square().sum()):.4f} (slope {float((c(y)*c(x)).sum()/c(x).square().sum()):.3f})';o=lambda x:x.reshape(H,10,128,D).transpose(0,1)
        print(f'[cpu] {role}: all units at once against kvarn.signed, relative {e2:.1e}, equal {torch.equal(a,b)}; toy data, squared error on the exact values: KIVI 2 bit {f(o(k(X,2)),U)}, signed {f(a,U)}, 3 bit {f(V,U)}, 3 -> signed plain {f(enc(V,role,ks),U)}, slope one {f(enc(V,role,ks,slope1f),U)}; on the stored 3-bit values: plain {f(enc(V,role,ks),V)}, slope one {f(enc(V,role,ks,slope1f),V)}',flush=True)
    # the prompt's own attention: chunk169's function with the signed code against a plain loop
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as AF
    hm=EF.HP.hadamard(D,X.device).float();n=600;q,k,v=torch.randn(1,16,n,D,generator=g).to(BF),(data(g,n).float()@hm).to(BF)[None],(data(g,n).float()@hm).to(BF)[None];md=types.SimpleNamespace(layer_idx=7,num_key_value_groups=4,training=False);J.cur=0;J.sg=0;fn=sdpa(AF['sdpa']);o=fn(md,q,k,v,None,scaling=1/16)[0];J.cur=None;assert J.sg==2;ko,vo=k[0].float(),v[0].float();S={}
    for role,x in(('K',k),('V',v)): nq=(n-1)//128-1;y=(x[0,:,:nq*128].float()@hm).to(BF).reshape(H,nq,128,D).transpose(0,1);S[role]=(direct(y,role,[key(0,7,role,b) for b in range(nq)]).transpose(0,1).flatten(1,2).float()@hm.T).to(BF).float()
    y=torch.empty(n,16,D)
    for s_ in range(n):
        c0=s_//128*128;qt=128*max(0,(c0-1)//128-1) if c0 else 0;K,V=(torch.cat([S[r_][:,:qt],x[:,qt:s_+1]],1) for r_,x in(('K',ko),('V',vo)));y[s_]=(torch.softmax(q[0,:,s_].float().view(H,4,D)@K.transpose(1,2)/16,-1)@V).reshape(16,D)
    e=float(rel(o[0].reshape(n,16,D),y));assert e<.02,e;assert (Q.qpack.__module__,Q.qunpack.__module__)==('engine93hq',)*2;print(f'[cpu] prompt attention of an SPs row (chunk169) against a plain loop over tokens with kvarn.signed blocks: relative {e:.1e}')
    import mk123 as MK;ran=dd=0
    for j in ARMS:
        for M in(MK.M,MK.M48,45_000_000,37_000_000):
            for p in(28,128,129,166,568,1543):
                L=Row(j,tgt(p),M,p);end=p+8192 if M==MK.M or j=='LzD' else p+1500;F=MK.sim(j,PB,p,end,M)
                if None in F.values(): assert j!='LzD' and (M!=MK.M or j=='SPs');continue
                ran+=1
                for n in range(p+1,end+1):
                    if tgt(n)-len(L.b): L.add(tgt(n)-len(L.b),n)
                    assert (len(L.slot),L.now(),L.nd)==F[n][1:] and L.now()<=M,(j,p,n,L.a,L.now(),F[n])
                    q=[b for b,w in enumerate(L.b) if w==0];assert q==list(range(-(-p//128),-(-p//128)+L.nd)) and sorted(L.slot)==[b for b,w in enumerate(L.b) if w==2]
                dd+=L.nd
    print('[cpu] ledger and 2-bit blocks = the closed formula of mk123.sim at every token; dropped = the oldest after the prompt,',ran,'cases,',dd,'drops');assert ran>=20 and dd>50
def glue():
    """install, prompts, packing, policy, conversion, both arenas, attention, checks and finish on the smoke spec. Real: Row, arenas, window, state conversion's bookkeeping; stubs: model, prefill, layer steps, br185's loop, the three attention kernels (torch twins)"""
    import tempfile,gdn126s as G,trishim190 as TR,fitref168
    torch.set_grad_enabled(False);cp=torch.device('cpu');global CHK;CHK=True;rows=[dict(x,n_end=min(x['n_end'],2600)) for x in SPEC['rows']];SPEC['rows']=rows;N=len(rows);tmp=tempfile.mkdtemp();pl=torch.load(os.environ['E168_PLAN'],map_location='cpu',weights_only=False)['plan'];pl={q:(torch.as_tensor(np.asarray(pl[q][0])),torch.as_tensor(np.asarray(pl[q][1])).float()) for q in pl}
    lay={q:types.SimpleNamespace(bits=pl[q][0],H=32) for q in range(24)};st={q:dict(mode=torch.ones(N,dtype=torch.int32),**{n:torch.ones(N,2) for n in R.QN}) for q in range(24)};ss=types.SimpleNamespace(lay=lay,dev=cp);d170.TC.clear();C.CS.clear();torch.cuda.synchronize=lambda *a:None;g=torch.Generator().manual_seed(0);end=max(len(x['prompt_ids'])+x['n_end'] for x in rows)+1;Tc=P.up(end,1024);att=list(range(3,32,4))
    e0=types.SimpleNamespace(probe={i:dict(kind='static',bk=3,bv=3) for i in att},nkv=4,hd=256,dev=cp,capture=None);lys={i:P.ArenaLayer(e0,i,Tc) for i in att};sl=types.SimpleNamespace(state={'S':st},items=[None]*N,lens=torch.zeros(N,dtype=torch.long),done={},rows=[None]*N,cache=types.SimpleNamespace(layers=lys),meta_h=torch.tensor([3,3,Tc],dtype=torch.int32).expand(8,N,3),set_meta=lambda r:None);KN.update(split=st_split,ring=st_ring,merge=st_merge);EI.attend_arena_i=st_f0
    base=data(g,1999);col=lambda r,n:base[:,(n*7+13*r)%1999]
    class Eng:
        _target=staticmethod(lambda n:128*tgt(n))
        def step(s,sl_,toks,m=None):
            for q in range(24): C.CS[q][1][torch.tensor([x is not None for x in sl_.items])&(st[q]['mode']==2),:,0]+=1
            for r in range(N):
                n=int(sl_.lens[r])
                if sl_.items[r]: 
                    for z,i in enumerate(att): lys[i].wk[r][:,n%256]=col(r,n+z);lys[i].wv[r][:,n%256]=col(r+5,n+z)
            for r in range(N): sl_.lens[r]+=sl_.items[r] is not None
            EF.EngineF._pack_rows(s,sl_);return torch.zeros(N,50)
    def pf(ids): d170.TC.clear();d170.TC.update({q:1 if BR.B.FP['on'] else -(-len(ids)//128) for q in range(24)})
    for q in range(24): C.CS[q]=(None,torch.zeros(N,32,5))
    eng=Eng();vars(eng).update(state_store=ss,dev=cp,prefill=pf,att=att,nkv=4,hd=256,graph_info=dict(failed=None,replays=1));EF.EngineF._pack_rows=lambda s,sl_:P.EngineArena._pack_rows(s,sl_);BN.EI.build=lambda *a,**k:(eng,None);BR.apply185=lambda e,s_,td,a,b:[d['mode'].__setitem__(r,2) for r,_ in td for d in st.values()]
    def loop():
        e,_=EI.build();J.arg.update({i:(1/16,(Tc+1023)//1024) for i in att})
        for r,x in enumerate(rows):
            L=len(x['prompt_ids']);e.prefill(list(x['prompt_ids']));t=e._target(L);sl.rows[r]={i:[[(3,3,Tc)],[],0] for i in att};sl.lens[r]=L;sl.done[r]=t;sl.items[r]=dict(x=x,_gen=[0])
            for z,i in enumerate(att):
                f=lambda o,a,b:torch.stack([col(r+o,n+z) for n in range(a,b)],1)
                if t: lys[i].put_all(r,'K',3,Tc,f(0,0,t));lys[i].put_all(r,'V',3,Tc,f(5,0,t))
                p=torch.arange(t,L)%256;lys[i].wk[r][:,p]=f(0,t,L);lys[i].wv[r][:,p]=f(5,t,L)
        BR.apply185(e,sl,[(r,x['sched'][0][1]) for r,x in enumerate(rows)],None,None)
        while any(sl.items):
            e.step(sl,None,N)
            for r,it in enumerate(sl.items):
                if it: it['_gen'].append(0);sl.items[r]=it if len(it['_gen'])<it['x']['n_end'] else None
            for r in range(N):
                if sl.items[r] is None: sl.lens[r]=0;sl.done.pop(r,None)
    out=tmp+'/o';BR.main=loop;C.finish=lambda o:None;BN.main=lambda:(BN.install(),loop());sys.argv+=['--out',out];main();q=np.load(out+'.j107.npz');import mk123 as MK
    print('[cpu] glue:',MK.check(q,rows,PB));assert J.nkd and any('dropped ones at -inf' in k for k in J.ck) and any(J.ex) and all((d['qp'][r]==0).all()==J.ex[r] for d in st.values() for r in range(N));assert J.nk and any('with 2-bit' in k for k in J.ck) and any('3 -> 2' in k for k in J.ck);print('[cpu] ALL PASS')
if __name__=='__main__': (cpu(),glue()) if CPUT else main()
