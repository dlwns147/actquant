"""hy372.py replay SPEC [SPEC ..] (container) = the replay of hy363q.py, same specs, same outputs (b/SPEC.jsonl.kl.npz: kl, rids, names), faster. LAST LINE '[hy372] DONE'. Codecs, KV codes, rotations, prompt pass and model loading ARE hy363q.py's (imported), only the token loop is new.
WHY  hy363q.py takes .3 s a token on an A100. From reading: (1) attention copies K and V in FP32 once for every query head (Falcon-H1R: 2 -> 12 heads) at every token and layer, about 100 GB of memory traffic a token; (2) some hundred small kernels a layer launched one by one from Python, 44 layers;
     (3) at a fold, for every layer and width .any() and boolean indexing = about 1,000 waits for the card; .cpu() once a token; (4) transformers' own cache (never read) is copied to grow by one at every token, a 4-D mask is built and thrown away; (5) one text at a time, though the weights are read from memory once a token whatever the batch.
HOW IT DEPARTS FROM hy363q.py
  state   one buffer [layer, row, head, N, V], in place. The fold follows the whole step (a token reads the state BEFORE its fold, so nothing changes), all layers together, one call a width and rounding on index lists made on the host and made again only when a width changes
  KV      one buffer [role, layer, row, head, column, D], FP32 as before; its rotated copy in BF16 (codes ARE BF16, so nothing is lost) unless a unit still exact is cut later. Queries of one KV head multiply that head's K, V directly, nothing is repeated. The token that leaves the exact V window is coded for all layers at once
  texts   HY_TEXTS=n (default 1; 0 = as many as fit): n texts in one batch, each with its own arms, rotation, cuts, length. Texts are set flush RIGHT: all write the same column, columns before a shorter prompt are masked with -inf (weight exactly 0), positions, 128-blocks and cut times count from the text's own first token.
          A text that ends early runs on over token 0 and its numbers are thrown away (NaN in the file, as before). Several SPECs of one model are put together and written apart
  layout  the state lies in memory as in the old program, [V, N] (there by accident of a transposed view): with another order the sums over N differ in the last bit and the draws land on other values
  host    the loop waits for the card only where widths change; KL, tokens, places are counted on the card
  graph   HY_MODE=graph (default): the whole step (KL, model, state write, attention, V code) is recorded once as a CUDA graph and played again: the same kernels without Python. A graph has one attention length, so columns up to the next multiple of HY_BUCKET=512 are read, the unwritten ones masked. If recording fails it says NO GRAPH and goes on as fast
          HY_MODE=fast: the same step launched from Python | HY_MODE=safe: every operation in the shape and order of hy363q.py (repeated K, V, layer by layer): bit for bit the old numbers for one text, slow
  draws   HY_DRAW=old (one text): the uniform numbers of the stochastic rounding are asked for in the old order and sizes, so they are the old ones for the same seed; default: one call a width, other values, same law. HY_SEED=n seeds batch i with n + i; default: from the text's name. (hy363q.py sets no seed: its draws differ from run to run)
  fast and graph are NOT bit for bit: sums of products over D, N or the length are taken by other matrix kernels and in one rounding instead of two (addcmul), a change of about 1e-7 in FP32 that now and then turns a BF16 rounding: test372.sh measures it against a change of batch size in the old program.
KEYS as in hy363q.py: state, kv, ev, basis, wq, nx, rs, fix, al, open."""
import json,math,os,sys,time,zlib,importlib,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import hy363q as H;from hy363q import SW,P9,SEG,mm,kcode,klower,kcode_t,scode,Rot,int8;from hyb322c import codec,fp8
A_=H.A_;DEV='cuda';RING=2*SEG;env=lambda k,d:os.environ.get(k,d)
class G: pass
g=G();g.mode=None
# ---------------------------------------------------------------- one token
dvf=lambda a,b:a/(b+(b==0))                                                     # dv() where b = 0 only if a = 0: same bits, no scalar brought to the card
def fp8f(x): s=x.abs().amax(-1,keepdim=True).float()/448;return dvf(x.float(),s).clamp(-448,448).to(torch.float8_e4m3fn).float()*s
def int8f(x): s=x.abs().amax(-1,keepdim=True).float()/127;return torch.round(dvf(x.float(),s)).clamp(-127,127)*s
def wr(y,k,l):
    """what the waiting write keeps of y (k 0: u, 1: B): W 0 exact, 1 FP8, 2 INT8"""
    w=(g.WF if g.fold and g.WF is not None else g.W)[k][l];a,b=(fp8,int8) if g.safe else (fp8f,int8f);y1=torch.where(w==1,a(y),y);return torch.where(w==2,b(y),y1) if g.i8 else y1
def step_scan(m,x,B,C,dt):
    b=x.shape[0];h,V,N,Gr=m.num_heads,m.head_dim,m.ssm_state_size,m.n_groups;l=g.sl[m.layer_idx];ex=lambda z:z.view(b,Gr,N).float().repeat_interleave(h//Gr,1);x=x.view(b,h,V).float();d=torch.nn.functional.softplus(dt[:,0].float()+g.con[l][0]);u,Bf=d[...,None]*x,ex(B);uw,Bw=wr(u,0,l),wr(Bf,1,l)
    S=g.S[l];S.mul_((-d*g.con[l][1]).exp()[...,None,None])
    if g.safe: R=S+Bf[...,:,None]*u[...,None,:];S.add_(Bw[...,:,None]*uw[...,None,:]);y=(ex(C)[...,:,None]*R).sum(-2)
    else: R=torch.addcmul(S,Bf[...,:,None],u[...,None,:]);S.addcmul_(Bw[...,:,None],uw[...,None,:]);y=(ex(C)[...,None,:]@R)[...,0,:]
    return (y+x*g.con[l][2]).to(dt.dtype).view(b,1,-1)
def step_att(z,q,k,v,sc):
    K,V_=g.X[0,z],g.X[1,z];K.index_copy_(2,g.col,k.float());V_.index_copy_(2,g.col,v.float());n=g.h
    if g.safe: return H.sdpa(q.float(),K[:,:,:n],V_[:,:,:n],g.MH[::K.shape[1],None,:,:n]==0 if g.mask else None,sc).to(q.dtype).transpose(1,2)
    b,hk,N,D=K.shape;a=torch.bmm(q.float().reshape(b*hk,-1,D),K.view(b*hk,N,D)[:,:n].transpose(1,2))*sc
    if g.mask: a=a+g.MH[:,:,:n]
    return torch.bmm(a.softmax(-1),V_.view(b*hk,N,D)[:,:n]).view(b,-1,1,D).to(q.dtype).transpose(1,2)
def after():
    """what step_att of hy363q.py does once the token has read: its K, V rotated into the ring, the V that leaves the window coded"""
    n=g.n;c=n-SEG
    if g.safe:
        for t in g.tx:
            for z in range(len(g.A)):
                for r in(0,1): g.E[r,z,t.s,:,n%RING]=t.rot[z].f(g.X[r,z,t.s,:,n],r)
                if c>=t.o: put(z,1,t,c,c+1)
        return
    _,A,b,hk,N,D=g.X.shape;x=g.X.index_select(4,g.col);g.E.index_copy_(4,g.col%RING,torch.bmm(x.view(-1,hk,D),g.rt).view(x.shape))
    if c<0: return
    c=g.col-SEG;w=g.KB[1];q=(w<16)[...,None,None];x=g.E[1].index_select(3,c%RING);y=torch.where(q,mm(x,w.clamp_max(8).float()[...,None,None]),x);g.R[1].index_copy_(3,c,y.to(g.R.dtype));g.X[1].index_copy_(3,c,torch.where(q,torch.bmm(y.view(-1,hk,D),g.rt[A*b:].transpose(1,2)).view(y.shape),g.X[1].index_select(3,c)))
def put(z,r,t,a,b):
    """columns a .. b of one text coded at the widths in force (hy363q.py put)"""
    i=torch.arange(a,b,device=DEV)%RING;x=g.E[r,z,t.s][:,:,i];w=g.KB[r,z,t.s];q=(w<16)[...,None,None];y=torch.where(q,kcode_t(x,r,w.clamp_max(8).float()[...,None,None]),x);g.R[r,z,t.s,:,a:b]=y.to(g.R.dtype);g.X[r,z,t.s,:,a:b]=torch.where(q,t.rot[z].b(y,r),g.X[r,z,t.s,:,a:b])
def klrow(): l=g.lg.log_softmax(-1);q=l[:1] if len(g.tx)==1 else l.index_select(0,g.base);g.KL.index_copy_(1,g.tt,(q.exp()*(q-l)).sum(-1)[:,None])
def step():
    klrow()
    if g.mask: g.MH.index_fill_(2,g.col,0.)
    g.lg.copy_(g.model(input_ids=g.GEN.index_select(1,g.tt),position_ids=g.pos,attention_mask=dict(full_attention=None,linear_attention=None),cache=g.c,use_cache=True,logits_to_keep=1).logits[:,-1].float());after()
    for i in(g.col,g.tt,g.pos): i.add_(1)
class Conv:
    """what the layers ask of a cache in one-token steps: the convolution's last inputs; K and V are ours"""
    def __init__(s): s.st={}
    def get_conv_state(s,j,state_idx=0): return s.st[j]
    def is_recording_past(s,j): return False
    def increase_count(s,*a): pass
    def update(s,k,v,j,*a,**kw): return k,v
    def get_seq_length(s,*a): return g.n
def patch(mod):
    """over hy363q.py's patch, which stays below and does the prompt (its mode None = the model's own code)"""
    sc0,at0=mod.mamba2_scan_forward,mod.eager_attention_forward
    def scan(m,x,B,C,dt,cache,**kw): return sc0(m,x,B,C,dt,cache,**kw) if g.mode is None else step_scan(m,x,B,C,dt)
    def att(m,q,k,v,mask,scaling=None,dropout=0.,**kw): return at0(m,q,k,v,mask,scaling=scaling,dropout=dropout,**kw) if g.mode is None else (step_att(g.al[m.layer_idx],q,k,v,scaling if scaling is not None else m.scaling),None)
    mod.mamba2_scan_forward=scan;mod.eager_attention_forward=att
def attach(model,mod): patch(mod);g.model=model;g.M,g.A,g.sl,g.al=H.g.M,H.g.A,H.g.sl,H.g.al;g.con=[(m.dt_bias.float(),torch.exp(m.A_log.float()),m.D.float()[:,None]) for m in g.M]
# ---------------------------------------------------------------- folds
def plan(skip=()):
    """[(width, rounding, places in S [layer x row x head], first and last of the draws of that width)]; safe: layer by layer as hy363q.py"""
    L,b,h=g.HB.shape;ok=np.ones((b,1),bool);ok[list(skip)]=False;rb=np.zeros(g.HB.shape,bool) if g.HR is None else np.take_along_axis(g.HR,g.HB[...,None],3)[...,0];pl=[];mx=10**9 if g.safe else max(1,g.chunk//(4*g.S.shape[-1]*g.S.shape[-2]))
    for l in range(L) if g.safe else [slice(None)]:
        for k in(0,1):
            for w in SW:
                i=np.flatnonzero((g.HB[l]==w)&(rb[l]==k)&ok)+(l*b*h if g.safe else 0)
                for a in range(0,len(i),mx):
                    p=i[a:a+mx];q=dict(w=w,k=k,i=torch.from_numpy(p).to(DEV),a=a,e=a+len(p))
                    if g.amp is not None: r=p//h%b;q.update(al=torch.tensor(g.amp[r],device=DEV)[:,None,None],j=torch.from_numpy(np.where(g.op[r],p+(g.hbase[r]-r)*h,p)).to(DEV))
                    pl.append(q)
    g.cnt=[(l,w,n) for l in range(L) for w in SW if(n:=int(((g.HB[l]==w)&rb[l]&ok).sum()))];return pl
def fold(skip=None):
    if skip is not None or g.dirty: g.pl=plan(skip or ());g.dirty=skip is not None
    N,V=g.S.shape[-2:];F=g.S.transpose(-1,-2).view(-1,V,N);U={};tr=lambda y:y.transpose(-1,-2)      # memory order V, N as in the old program (its state is a view of transformers' [V, N]): sums over N and the draws run in it, but for the draws at 2 bit
    if g.draw and not g.safe:
        for l,w,n in g.cnt: U.setdefault(w,[]).append(tr(torch.rand(n,N,V,device=DEV)) if w==2 else torch.rand(n,V,N,device=DEV))
        U={w:torch.cat(u) for w,u in U.items()}
    for q in g.pl:
        i=q['i'];x=tr(F.index_select(0,q.get('j',i)));o=scode(x,q['w'],tr(U[q['w']][q['a']:q['e']]) if U else None) if q['k'] else codec(x,q['w'])
        F.index_copy_(0,i,tr(o) if g.amp is None else F.index_select(0,i)+q['al']*tr(o-x))
# ---------------------------------------------------------------- cuts
def low(y,r,c,w):
    for u in range((5 if c>=16 else c)-1,w-1,-1): y=kcode(y,'KV'[r],u) if c>=16 and u==4 else klower(y,'KV'[r],u)
    return y
def setkv(z,r,t,a,h,w):
    """unit of row a (of text t) to width w from what is stored; the widths' copy on the card is renewed by push()"""
    n=g.n-t.o;e=n//SEG*SEG if r==0 else max(0,n-SEG);a+=t.s.start
    if e: s=slice(t.o,t.o+e);y=low(g.R[r,z,a,h,s].float(),r,int(g.HK[r,z,a,h]),w);g.R[r,z,a,h,s]=y.to(g.R.dtype);g.X[r,z,a,h,s]=t.rot[z].b(y,r)
    g.HK[r,z,a,h]=w
def push(s=True,k=True):
    if k: g.KB.copy_(torch.from_numpy(g.HK))
    if s:
        g.dirty=True;d=(g.HB<16).astype(np.uint8);W=np.stack([np.where(g.wq[q][None,:,None]<0,d,g.wq[q][None,:,None]) for q in(0,1)]).astype(np.uint8);g.W.copy_(torch.from_numpy(W[...,None]))
        if g.WF is not None: g.WF.copy_(torch.from_numpy((W*~g.nx[None,None,:,None])[...,None]))
def cuts(t):
    s=k=False
    for x,a,q,*u in g.ev.get(t,()):
        if q=='s': g.HB[u[0],x.s.start+a,u[1]]=u[2];s=True
        else: setkv(u[0],u[1],x,a,u[2],u[3]);k=True
    if s or k: push(s,k)
# ---------------------------------------------------------------- a batch of texts
def late(ar):
    """is a KV unit cut after token 0 that was exact until then?"""
    for q in ar:
        kv=q.get('kv')
        if isinstance(kv,int) and kv<16: continue
        c={tuple(u[:3]) for u in kv or [] if u[3]<16} if not isinstance(kv,int) else ()
        if any(e[1]=='k' and tuple(e[2:5]) not in c for e in q.get('ev') or []): return True
    return False
def size(B):
    """bytes a batch needs"""
    m,a=g.M[0],g.A[0];D=a.head_dim;hk=a.k_proj.out_features//D;b=sum(len(x.ar) for x in B);N=max(x.P for x in B)+max(x.n for x in B)+1;return b*(len(g.A)*2*hk*D*(N*(8 if any(late(x.ar) for x in B) else 6)+4*RING)+len(g.M)*m.num_heads*m.ssm_state_size*m.head_dim*4)
def run(B,seed):
    """B: texts with x (row of the SPEC), ar, P, n (tokens given) -> KL [row, token] on the host"""
    t0=time.time();b=sum(len(x.ar) for x in B);T=max(x.n for x in B);Pm=max(x.P for x in B);N=Pm+T+1;L,A=len(g.M),len(g.A);m=g.M[0];g.tx=B;g.safe=g.md=='safe';g.graph=g.md=='graph';g.mask=len(B)>1 or g.md=='graph';assert not g.draw or len(B)==1,'HY_DRAW=old needs one text a batch'
    ar=[q for x in B for q in x.ar];s=0
    for x in B: x.s=slice(s,s+len(x.ar));s+=len(x.ar);x.o=Pm-x.P
    row=[(x,a) for x in B for a in range(len(x.ar))];g.hbase=np.array([x.s.start for x,_ in row]);g.base=torch.from_numpy(g.hbase).to(DEV);g.HB=np.full((L,b,m.num_heads),16,np.int64);g.S=torch.empty(L,b,m.num_heads,m.head_dim,m.ssm_state_size,device=DEV).transpose(-1,-2);g.c=Conv();g.GEN=torch.zeros(b,T,dtype=torch.long,device=DEV);g.KL=torch.full((b,T),torch.nan,device=DEV);g.X=None;g.ev={};g.dirty=True;g.fold=False;g.WF=None
    F_={None:-1,'exact':0,'fp8':1,'int8':2};g.wq=[np.array([F_[(q['wq'] if isinstance(q.get('wq'),list) else [q.get('wq')]*2)[k]] for q in ar]) for k in(0,1)];g.i8=any((w==2).any() for w in g.wq);g.nx=np.array([bool(q.get('nx')) for q in ar]);g.W=torch.zeros(2,L,b,m.num_heads,1,dtype=torch.uint8,device=DEV);g.WF=torch.zeros_like(g.W) if g.nx.any() else None
    g.amp=np.array([float(q.get('al',1)) for q in ar],np.float32) if any('al' in q or 'open' in q for q in ar) else None;g.op=np.array([bool(q.get('open')) for q in ar]);fx=[i for i,q in enumerate(ar) if q.get('fix')];rs=[(i,q['rs']) for i,q in enumerate(ar) if q.get('rs')];g.HR=None
    if any(q.get('basis') for q in ar):
        assert g.amp is None;g.HR=np.zeros((L,b,m.num_heads,17),bool)
        for i,q in enumerate(ar):
            if q.get('basis')==1: g.HR[:,i]=True
            else:
                for u in q.get('basis') or []: g.HR[u[0],i,u[1],u[2] if len(u)>2 else slice(0,16)]=True
    assert not(fx and g.draw and g.HR is not None);assert all(x.ar[0]['name']=='exact' for x in B) or g.amp is None and not rs
    for x in B:
        g.mode=None;lg,c,P=H.prompt(g.model,x.x);assert P==x.P;k0=c.layers[g.A[0].layer_idx].keys;hk,D=k0.shape[1],k0.shape[3];na=len(x.ar);x.rot=[Rot(x.x['rid'],z,D,DEV) for z in range(A)]
        if g.X is None:
            g.X=torch.zeros(2,A,b,hk,N,D,device=DEV);g.R=torch.zeros(2,A,b,hk,N,D,device=DEV,dtype=torch.float32 if any(late(y.ar) for y in B) else torch.bfloat16);g.E=torch.zeros(2,A,b,hk,RING,D,device=DEV);g.HK=np.full((2,A,b,hk),16,np.int64);g.KB=torch.full((2,A,b,hk),16,device=DEV);g.lg=torch.empty(b,lg.shape[-1],device=DEV)
        g.lg[x.s]=lg.expand(na,-1);g.GEN[x.s,:x.n]=torch.tensor(x.x['gen'][:x.n],device=DEV)[None];i0={}
        for m_ in g.M: j=m_.layer_idx;g.S[g.sl[j],x.s]=H.g.S[j].float().transpose(-1,-2);y=c.get_conv_state(j,state_idx=0);g.c.st.setdefault(j,torch.zeros(b,*y.shape[1:],dtype=y.dtype,device=DEV))[x.s]=y
        for a,q in enumerate(x.ar):
            i=x.s.start+a
            if isinstance(q.get('state'),int): g.HB[:,i]=q['state']
            for l,h,w in (q['state'] if isinstance(q.get('state'),list) else []): g.HB[l,i,h]=w
            for z,r,h,w in ([(z,r,h,q['kv']) for z in range(A) for r in(0,1) for h in range(hk)] if isinstance(q.get('kv'),int) else q.get('kv') or []): i0.setdefault((z,r),[]).append((a,h,w))
            for e in q.get('ev') or []: g.ev.setdefault(e[0],[]).append((x,a,*e[1:]))
        p=torch.arange(max(0,P-RING),P,device=DEV);s=slice(x.o,x.o+P)
        for z,m_ in enumerate(g.A):
            for r,y in enumerate((c.layers[m_.layer_idx].keys,c.layers[m_.layer_idx].values)):
                y=y.float().expand(na,-1,-1,-1);g.X[r,z,x.s,:,s]=y;w=x.rot[z].f(y,r);g.E[r,z,x.s][:,:,(p+x.o)%RING]=w[:,:,p];e=P//SEG*SEG if r==0 else max(0,P-SEG)
                for a,h,b_ in i0.get((z,r),()):                                    # coded in FP32 here, before the rotated copy goes to BF16
                    i=x.s.start+a
                    if e: v=low(w[a,h,:e],r,int(g.HK[r,z,i,h]),b_);w[a,h,:e]=v;g.X[r,z,i,h,s.start:s.start+e]=x.rot[z].b(v,r)
                    g.HK[r,z,i,h]=b_
                g.R[r,z,x.s,:,s]=w.to(g.R.dtype)
        del c,k0,y,w;H.g.S=None
        if DEV=='cuda': torch.cuda.empty_cache()
    g.rt=torch.stack([x.rot[z].M[r] for r in(0,1) for z in range(A) for x,_ in row]) if not g.safe else None;g.n=Pm;g.col,g.tt=torch.tensor([Pm],device=DEV),torch.tensor([0],device=DEV);g.pos=torch.tensor([[Pm]] if len(B)==1 else [[x.P] for x,_ in row],device=DEV);g.MH=None
    if g.mask:
        g.MH=torch.full((b*hk,1,N),-torch.inf,device=DEV)
        for i,(x,_) in enumerate(row): g.MH[i*hk:i*hk+hk,:,x.o:Pm]=0.
    torch.manual_seed(seed);push();fold(fx);g.mode='step';gr={};key=None;pool=torch.cuda.graph_pool_handle() if g.graph and DEV=='cuda' else None;g.played=g.rec=0;t1=time.time()
    for t in range(T):
        cuts(t)
        if t==T-1: klrow();break
        g.n=Pm+t;g.h=g.n+1;f=(t+1)%P9==0;g.fold=f
        if g.graph and DEV!='cuda': g.h=min(N,(g.n//g.bk+1)*g.bk);step()           # CPU check of the lengths and masks a graph would have
        elif g.graph and t>1 and g.n>=SEG:                                         # two steps from Python first: libraries set themselves up
            g.h=min(N,(g.n//g.bk+1)*g.bk);k=(g.h,f and g.WF is not None)
            if k not in gr:
                old=gr if key!=g.h else {};gr=gr if key==g.h else {};key=g.h        # the old graph lives until the new one is made: they share memory
                try:
                    q=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(q,pool=pool): step()
                    gr[k]=q;g.rec+=1
                except Exception as e: print('[hy372] NO GRAPH, going on as fast:',repr(e)[:400],flush=True);g.graph=False;gr={};g.h=g.n+1;torch.cuda.set_stream(torch.cuda.default_stream())
                old=None
            if g.graph: gr[k].replay();g.played+=1
            else: step()
        else: step()
        if f:
            fold()
            for i,p in rs:
                if (t+1)//P9%p==0: g.S[:,i]=g.S[:,g.hbase[i]]
        for x in B:
            if (d:=x.P+t+1)%SEG==0 and t<x.n:
                for z in range(A): put(z,0,x,x.o+d-SEG,x.o+d)
        g.n+=1
    kl=g.KL.cpu().numpy();g.mode=None;g.sec=(time.time()-t1)/T;gb=torch.cuda.max_memory_allocated()/2**30 if DEV=='cuda' else 0
    print(f'batch of {len(B)} texts, {b} rows, {g.md}: set up {t1-t0:.0f} s, {g.sec:.4f} s a step, {g.sec/len(B):.4f} s a step and text; graphs made {g.rec}, steps played {g.played} of {T}; peak GB {gb:.1f}',flush=True)
    for x in B:
        kl[x.s,x.n:]=np.nan;s=np.nansum(kl[x.s],-1);nm=[q['name'] for q in x.ar];print(x.x['rid'],'prompt',x.P,'tokens',x.n,round(time.time()-t0),'s KL sum',dict(zip(nm,s.round(2).tolist())) if len(nm)<20 else s.round(2)[:8].tolist(),'peak GB',round(gb,1),flush=True)
    for k in('X','R','E','S','c','KL','GEN','lg','MH','rt','W','WF','KB','pl','ev'): setattr(g,k,None)
    del gr
    if DEV=='cuda': torch.cuda.empty_cache()
    return kl
def load(path,dt): model=H.load(path,dt);attach(model,importlib.import_module(f'transformers.models.{model.config.model_type}.modeling_{model.config.model_type}'));return model
@torch.no_grad()
def replay(*names,model=None):
    g.md=env('HY_MODE','graph');g.draw=env('HY_DRAW','')=='old';g.bk=int(env('HY_BUCKET','512'));g.chunk=int(env('HY_CHUNK',str(2**28)));nt=int(env('HY_TEXTS','1'));assert g.md in('graph','fast','safe'),g.md
    J=[json.load(open(A_+f'E-0191/specs/{n}.json')) for n in names];assert len({(j['model'],j.get('dtype')) for j in J})==1,'one model a run'
    if model is None: load(J[0]['model'],torch.float32 if J[0].get('dtype')=='fp32' else torch.bfloat16)
    X=[];ARM=lambda j,x:j['arms'] if isinstance(j['arms'],list) else j['arms'][x['rid']]
    for q,j in enumerate(J):
        for i,x in enumerate(j['rows']): y=G();y.q,y.i,y.x,y.ar=q,i,x,ARM(j,x);y.P=len(x['prompt_ids']);y.n=len(x['gen'][:j['T']]);X.append(y)
    X.sort(key=lambda y:y.P);out=[np.full((len(j['rows']),max(len(ARM(j,x)) for x in j['rows']) if isinstance(j['arms'],list) else max(len(a) for a in j['arms'].values()),j['T']),np.nan,np.float32) for j in J];free=1e18 if DEV!='cuda' else torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved()-torch.cuda.memory_allocated()-8*2**30;k=0
    while X:
        n=1
        while n<len(X) and (nt==0 or n<nt) and size(X[:n+1])<=free: n+=1
        B,X=X[:n],X[n:];print('batch',k,[y.x['rid'] for y in B],f'KV and state {size(B)/2**30:.1f} GB of {free/2**30:.0f} free after 8 kept back',flush=True);kl=run(B,int(env('HY_SEED','0'))+k if env('HY_SEED','') else zlib.crc32(B[0].x['rid'].encode()));k+=1
        for y in B: out[y.q][y.i,:len(y.ar),:y.n]=kl[y.s,:y.n]
    for n,j,o in zip(names,J,out): np.savez_compressed(A_+f'E-0194/b/{n}.jsonl.kl.npz',kl=o,rids=[x['rid'] for x in j['rows']],names=np.array([json.dumps([q['name'] for q in ARM(j,x)]) for x in j['rows']]))
    print('[hy372] DONE',flush=True)
if __name__=='__main__': dict(replay=replay)[sys.argv[1]](*sys.argv[2:])
