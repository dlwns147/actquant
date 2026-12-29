"""state276.py (step 276b): one pool for the recurrent state and the KV pages. A cut frees bytes at once, and KV pages lie in them. Nothing existing is edited: refill276.py calls adapt(text) after pkv179k.adapt(text).
WHAT WAS HELD (100 texts)  joint187 (arm X): a full store for each of 8, 6, 4, 3, 2 bit and one for A2 = 13,9 + 37.4 MiB a text. EVERY arm, fixed state too: ls126.py's exact FP32 slab, 48 MiB a text, launched at each step for rows of mode 0; no row of these drivers is ever in mode 0
LAYOUT  one buffer, 24 x slots regions (layer, slot) of 540,672 B = 132 frames of 4,096 B, then the common pages.
  region  32 heads x 16,384 B (4 frames), then 32 x 512 B. A head never moves: its codes start at the start of its 16,384 B at every width, in the engine's own byte order. So the kernels keep their strides, and a store is only a table of offsets (lay6): all stores are the SAME tensors reg, reg16
          8, 6, 4, 3 bit: codes 2,048 w B; FP16 scales (128 rows, 128 columns) in the 512 B
          2 bit: codes 4,096 B, the 512 row scales in the 1,024 B behind them, column scales where they were. The first 256 of the 512 B are idle: + 256 B a 2-bit head over the ledger. The only change of a kernel (kern276.py): an address of its own for the column scales
          (a page table inside the kernels would save these 256 B, but new load shapes can turn the order of their sums)
  queue   one a head, the same at all widths (2,112 B), so a cut does not touch it
CUT     matrix decoded from the head's own bytes > coded at the new width in the workspace > written over the head's own first bytes > the rest goes to the KV free lists: whole frames as code pages (4,096 B), the others as side pages (1,024 B). Kept, in 1,024 B: 16 | 12 | 8 | 6 | 5 at 8 | 6 | 4 | 3 | 2 bit
FREE LISTS  a page is taken from the text's own freed state first, then from the common pages, then from what other texts have freed. When a slot gets its next text its region is whole again: a page of ANOTHER text still in it is moved (claim). Pages are named by number in st.tab, which the captured graph reads anew at every step
SIZE    slots x 8-bit state + the common pages the hungriest rows of the spec need beyond their own freed state at any token (needs6: the ledger itself is run). No row needs more, so the third source is a reserve
ORDER   at a block's end the state goes down BEFORE the KV of that token is written (the driver did it after; neither reads the other), so a text never holds more than its ledger + 256 B a 2-bit head
FIXED STATE (N, A, H, I, G)  one store at its plan's widths = the ledger's bytes already, nothing is ever freed; here the FP32 slab goes, KV pool as before
CHECKS  bytes held = ledger, every row and step; every 1,024 B of the pool has one owner (audit at the end; with J115_CHK=1 at every cut); all other bytes of the layer untouched by a cut
ENV     E276=1 | 0 (0: the present engine, only the tap added)   S276_TAP=n: every n cached tokens and after every cut crc32 of codes + scales + queue of all 768 heads and of all coded KV of a text -> OUT.crc276.npz (cmp276.py)"""
import os,types,zlib,numpy as np,torch
import pkv179k as PK
BS=PK.Store      # make() puts Store6 in its place
ON=os.environ.get('E276','1')=='1';TAP=int(os.environ.get('S276_TAP') or 0);G={}
NL,HH,FR,SD=24,32,4096,1024;CB=HH*16384;LB=CB+HH*512;LF=LB//FR;KEEP={8:16,6:12,4:8,3:6,2:5};QB=8*264;assert LB%FR==0
SLAB=NL*HH*128*128*4
class T: joint=False;st=None;eng=None;S=None;layers=[];crc={};seen={};wid=[];last=[];pk=0;ws=0;ncut=0
def freed(w0,w1):
    """head from w0 to w1 bit -> (whole frames, single 1,024 B pages) of its 16,384 B that become free, by number"""
    u=range(KEEP[w1],KEEP[w0]);f=[a for a in range(4) if all(4*a+i in u for i in range(4))];return f,[i for i in u if i//4 not in f]
# ---------------------------------------------------------------- offsets of a store
def lay6(L,dev):
    """gdn126.Lay -> the same layout inside the regions. heads: (b, codes, row scales, bytes, FP16 numbers); META[3] = column scales - 512 | - 128 (kern276.py)"""
    PR=G['PR'];M=[];A={};H_=[]
    for h,(b,_,_,nb,na) in enumerate(L.heads):
        assert b in KEEP and nb==2048*b and na==(640 if b==2 else 256);s=(CB+512*h)//2;co=16384*h;ao=(co+FR)//2 if b==2 else s;col=s+128;n=512 if b==2 else 128
        M.append([b,co,ao,col-n]);H_.append((b,co,ao,nb,na));A.setdefault(b,[]).append((h,torch.arange(co,co+nb),torch.cat([torch.arange(ao,ao+n),torch.arange(col,col+128)])))
    L.heads=H_;L.NB,L.NA=LB,LB//2;L.meta=torch.tensor(M,dtype=torch.int32,device=dev);PR._PL[id(L)]={b:(torch.tensor([x[0] for x in v],device=dev),torch.stack([x[1] for x in v]).to(dev),torch.stack([x[2] for x in v]).to(dev)) for b,v in A.items()};T.layers.append(L)      # kept: _PL goes by address
def idx(L,hs,dev):
    """places of the codes and scales of heads hs, in this order"""
    P=G['PR']._plan(L,dev);c,a=[],[]
    for h in hs: q=P[L.heads[h][0]];k=int((q[0]==h).nonzero()[0,0]);c.append(q[1][k]);a.append(q[2][k])
    return torch.cat(c),torch.cat(a)
def alloc(ss,mf,planA,planB,coA,coB,ka,kb):
    """sw194.alloc without its tensors: they are the pool's (make)"""
    SW=G['SW'];W=SW.W;dev=ss.dev;nl=len(ss.lay);W.kap,W.tau=kb;W.L,W.d,W.co,W.cs={},{},{},{};assert nl==NL and not SW.COPY;z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t,device=dev)
    for j in range(nl):
        L=ss.lay[j];bA,wA=planA[j];bB,wB=planB[j];assert L.bits==[int(b) for b in bA]==[8]*HH and torch.equal(L.w.cpu(),wA.float()),('the first store is not 8 bit in all heads',j);B=W.L[j]=SW.G.Lay(bB,wB,dev);assert B.H==L.H and set(B.bits)<=set(KEEP),'coded heads only';lay6(B,dev)
        if L.NB!=LB: lay6(L,dev)
        W.d[j]=dict(mode=torch.full((mf,),-1,dtype=torch.int32,device=dev));W.co[j]=torch.tensor(coB[j],device=dev).contiguous();W.cs[j]=z(mf,B.H,5)
    W.st=[z(mf,W.L[j].H,3) for j in range(nl)];W.cnt=z(mf,t=torch.int32);W.stub=types.SimpleNamespace(lay=W.L,dev=dev,base=types.SimpleNamespace(plan=planB,_pd={},group=ss.base.group));W.bits=np.array([[ss.lay[j].bits,W.L[j].bits] for j in range(nl)])
def noloss(L,x,dev): assert not np.any(x),'a loss of its own in a middle store is not kept here';return 0.,None
# ---------------------------------------------------------------- the pool
class Store6(BS):
    def __init__(s,layers,rows,blocks,cap,dev,first=False):
        BS.__init__(s,layers,rows,blocks,(0,0),dev,first);c,d=s.cap=tuple(map(int,cap));s.HF=NL*rows*LF;s.nF=s.HF+c+-(-d//4);s.buf=torch.zeros(s.nF*FR,dtype=torch.uint8,device=dev);s.C=s.buf.view(torch.int32).view(-1,1024);s.S=s.buf.view(torch.int16).view(-1,512)
        s.reg=[s.buf[j*rows*LB:(j+1)*rows*LB].view(rows,LB) for j in range(NL)];s.reg16=[x.view(torch.float16) for x in s.reg];a=s.HF+c;s.com=[list(range(a-1,s.HF-1,-1)),list(range(4*a+d-1,4*a-1,-1))];s.own=[[[] for _ in range(rows)] for _ in 'cs'];s.rel=np.zeros((2,rows),np.int64);s.hw=np.full((rows,NL*HH),8);s.cur=None;s.low=[c,d];s.lent=s.moved=0;s.most=(0,0,0)
        z=lambda *n,t:torch.zeros(rows,8,HH,*n,dtype=t,device=dev);s.q=[dict(qp=z(128,t=torch.uint8),qps=z(t=torch.float32),qv=z(128,t=torch.uint8),qvs=z(t=torch.float32)) for _ in range(NL)]
    def room(s,k): return len(s.com[k])+sum(map(len,s.own[k]))
    def _take(s,k,n):
        if n>s.room(k): raise PK.Full(f'pool full: {("code","side")[k]} pages, wanted {n}, free {s.room(k)} (common {len(s.com[k])} of {s.cap[k]}); slot {s.cur}')
        o=[]
        for i,l in enumerate([s.own[k][s.cur],s.com[k],*(x for r,x in enumerate(s.own[k]) if r!=s.cur)]):
            m=min(n-len(o),len(l))
            if m: o+=l[-m:];del l[-m:];s.lent+=m*(i>1)
            if len(o)==n: break
        s.low[k]=min(s.low[k],len(s.com[k]));return np.array(o,np.int32)
    def _give(s,k,p):
        for x in np.asarray(p).reshape(-1).tolist(): f=x if k==0 else x//4;(s.own[k][f//LF%s.rows] if f<s.HF else s.com[k]).append(x)
    def ensure(s,r,role,a,h,b,n,w):
        s.cur=r;s.nf=[s.room(0),s.room(1)];BS.ensure(s,r,role,a,h,b,n,w)
        if role=='V': s.S[s.t(s.h[a[:,None],r,h[:,None],np.arange(b,b+n)[None],10].ravel())]=0      # V's block fills token by token, and a lowering decodes the empty places too: a page that held state codes could give inf or NaN there
    def lower(s,r,*a,**k): s.cur=r;BS.lower(s,r,*a,**k)
    def reset(s,r): s.cur=r;BS.reset(s,r);s.claim(r)
    def cut(s,r,j,h,w):
        x=HH*j+h;a=(j*s.rows+r)*LF+4*h;f,u=freed(int(s.hw[r,x]),w);s.hw[r,x]=w;s._give(0,[a+i for i in f]);s._give(1,[4*a+i for i in u]);s.rel[0,r]+=len(f);s.rel[1,r]+=len(u)
    def claim(s,r):
        """the region of slot r whole again: pages of other texts in it move"""
        miss=[int(s.rel[k,r])-len(s.own[k][r]) for k in(0,1)];s.own[0][r],s.own[1][r]=[],[];s.rel[:,r]=0;s.hw[r]=8
        for k in(0,1):
            if not miss[k]: continue
            n=0
            for o in(0,1):
                for c in(range(4) if k==0 else(4,)):
                    e=s.h[...,6*o+c];f=e if k==0 else e//4;v=(np.arange(s.NB)<s.n[...,o,None])&(f<s.HF)&(f//LF%s.rows==r)
                    if k==0: v&=(c<s.w[...,o])[...,None]
                    I=np.argwhere(v)
                    for q in np.unique(I[:,1]): assert q!=r;i=I[I[:,1]==q].T;s.cur=int(q);old=e[tuple(i)].copy();new=s._take(k,len(old));X=(s.C,s.S)[k];X[s.t(new)]=X[s.t(old)];s.h[(*i,6*o+c)]=new;s._sync(int(q),0,s.NB);n+=len(old)
            assert n==miss[k],('pages lost',r,k,n,miss);s.moved+=n
        s.cur=r
    def state(s,r): return sum(KEEP[w]*SD*int((s.hw[r]==w).sum()) for w in KEEP)+NL*HH*(512+QB)
    def held(s): return dict(pools=s.nF*FR,used=int(s.by.sum()),table=(s.tab.numel()+s.wt.numel())*4,first=s.F.numel()*2,queue=sum(x.numel()*x.element_size() for q in s.q for x in q.values()))
    def owners(s):
        """every 1,024 B of the buffer: a head, a KV page, or free, once"""
        o=[];k=np.arange(16)[None]<np.array([KEEP[w] for w in s.hw.ravel()])[:,None];b=np.arange(16)+4*((np.arange(NL)[None,:,None]*s.rows+np.arange(s.rows)[:,None,None])*LF+4*np.arange(HH)).reshape(-1,1);o.append(b[k]);o.append((4*(np.arange(NL*s.rows)*LF+LF-4)[:,None]+np.arange(16)).ravel())
        for q in(0,1):
            v=np.arange(s.NB)<s.n[...,q,None]
            for c in range(4): o.append((4*s.h[...,6*q+c][v&(c<s.w[...,q])[...,None]][:,None]+np.arange(4)).ravel())
            o.append(s.h[...,6*q+4][v])
        for l in(s.com[0],*s.own[0]): o.append((4*np.array(l,np.int64)[:,None]+np.arange(4)).ravel())
        for l in(s.com[1],*s.own[1]): o.append(np.array(l,np.int64))
        n=np.bincount(np.concatenate(o),minlength=4*s.nF);p=4*(s.HF+s.cap[0])+s.cap[1];return len(n)==4*s.nF and (n[:p]==1).all() and not n[p:].any()
    def audit(s): assert s.owners(),'a page lost or used twice';assert np.array_equal(s.tab.cpu().numpy(),s.h) and np.array_equal(s.wt.cpu().numpy(),s.w) and np.array_equal(s.pm.cpu().numpy()>0,s.p)
    def report(s): return s.held()      # printed by finish()
def kv6(L): return len(L.b)*np.array([int(PK.widths(L).sum()),64])
def needs6(L,p,end):
    """pkv179k.needs, less what the text's own state has freed"""
    C={}
    def f():
        g=np.zeros(2,int)
        for x,k in L.hw.items():
            w=T.wid[k-2] if k>1 else T.last[x]
            if w not in C: C[w]=np.array([len(v) for v in freed(8,w)])
            g+=C[w]
        return np.maximum(kv6(L)-g,0)
    m=f()
    if p in L.tab: L.act(p);m=np.maximum(m,f())
    for n in range(128*(p//128+1),end+1,128):
        L.add(1,n)
        if L.now()>L.M: break
        m=np.maximum(m,f())
    return m
def make(g,eng,rows):
    """in place of PK.make"""
    T.eng=eng;R=g['RF'].rows if 'RF' in g else rows
    if not T.joint: assert not ON or not any(x['meta'].get('x') for x in R),'an exact state needs the FP32 slab';T.st=PK.make(g,eng,rows);return T.st
    X=g['S158'].X;W=g['V2'].W;T.wid=X.wid;T.last=sum((list(map(int,W.L[q].bits)) for q in range(NL)),[]);assert all(x['meta']['j']=='Tab' for x in R)
    PK.Store,PK.needs=Store6,needs6;st=T.st=PK.make(g,eng,rows)
    for w in(W,*X.M):
        for j in range(NL): w.d[j].update(codes=st.reg[j],aux=st.reg16[j],**st.q[j])
    MF=st.rows;a=st.held();m=2**20;print(f'[state276] one pool {a["pools"]/m:.1f} MiB for {MF} texts = 8-bit state (codes, scales) {st.HF*FR/m:.1f} + common pages (code, side) {st.cap} = {(st.nF-st.HF)*FR/m:.1f}; queues beside it {a["queue"]/m:.1f}. Not allocated: six state stores {MF*(sum(sum(b*2048+(1280 if b==2 else 512)+QB for b in L.bits) for w in(W,*X.M) for L in w.L.values())+NL*HH*(16384+512+QB))/m:.1f}, exact FP32 slab {MF*SLAB/m:.1f} MiB',flush=True);return st
# ---------------------------------------------------------------- a cut
@torch.no_grad()
def convert(eng,sl,r,g,n,chk=False,tally=None,bad=None):
    """state159b.convert in the one pool: same decode, same encode, same counters; g as there"""
    S=G['S158'];X,W,SW,BN,d170,V2=S.X,S.W,S.SW,S.BN,S.d170,S.V2;st=T.st;heads,w=g if isinstance(g,tuple) else (g,None);to=1 if w is None else 2+X.wid.index(w);ss=eng.state_store;t=int(d170.TT[r])-1;by={};E=[];last=NL-1;P=S.stores(sl.state['S']);N=(None,W,*X.M)[to];B,D=P[to];W8=lambda k,j,h:8 if k==0 else P[k][0][j].bits[h];raw=S.raw
    T.pk=max(T.pk,_mx());torch.cuda.reset_peak_memory_stats();base=torch.cuda.memory_allocated();T.ncut+=1
    for x in(range(NL*HH) if heads is None else sorted(heads)): by.setdefault(x//HH,[]).append(x%HH)
    if r not in W.sw: W.sw[r]=dict(t=len(sl.items[r]['_gen']),w0=BN.S.writes.get(r,0),E=None,rid=sl.items[r]['x']['rid'])
    for j,hs in by.items():
        i=torch.tensor(hs,device=ss.dev);fr=X.at[j][r,i].tolist();assert all(k!=1 and k!=to and (W8(to,j,h)<W8(k,j,h) or to==1 and W8(to,j,h)<=W8(k,j,h)) for k,h in zip(fr,hs)) and (to==1 or X.use[to-2][j,hs].all()),('a head goes down only, to a width it may have',r,j,hs,fr,to)
        assert all(int(P[k][1][j]['mode'][r])==2 for k in fr) and int(D[j]['mode'][r]) in(-1,2) and all(int(st.hw[r,HH*j+h])==W8(k,j,h) for k,h in zip(fr,hs))
        c=slice(None) if chk else slice(r,r+1);k0=r if chk else 0;old=st.reg[j][c].clone();qo={q:raw(st.q[j][q][c]).clone() for q in S.QN} if chk else {}
        XA=S.own_mat(P,r,j,t);co,au=S.encode(N,XA,j,t,ss.dev);ci,ai=S.idx(B[j],hs,ss.dev);b=D[j]
        if chk: Z=torch.zeros_like(XA);Z[i]=XA[i];c2,a2=S.encode(N,Z,j,t,ss.dev);ok=torch.equal(c2[ci],co[ci]) and torch.equal(raw(a2[ai]),raw(au[ai]));tally('state head: codes = those of the whole conversion, whatever the other heads hold, bytes',0,ok);ok or bad.append(('conversion depends on other heads',r,j))
        b['codes'][r,ci]=co[ci];b['aux'][r,ai]=au[ai];old[k0][ci]=co[ci];old.view(torch.float16)[k0][ai]=au[ai];N.cs[j][r,i]=0;N.st[j][r,i]=0
        ok=torch.equal(old,st.reg[j][c]) and all(torch.equal(v,raw(st.q[j][q][c])) for q,v in qo.items())
        if tally: tally('state heads left alone at a conversion, all other rows and the KV pages between them = before, bytes',0,ok)
        ok or bad.append(('bytes of others moved',r,j,n))
        X.at[j][r,i]=to;b['mode'][r]=2;X.arr[to,r,j,hs]=n
        for k in set(fr):
            if not bool((X.at[j][r]==k).any()): P[k][1][j]['mode'][r]=-1
        XB=SW.mat(B[j],b,r,j,t);e=((XB-XA).square().sum((1,2))/XA.square().sum((1,2)).clamp_min(1e-30))[i].cpu().numpy();X.err[to,r,j,hs]=e;E.append(e)
        for h in hs: st.cut(r,j,h,W8(to,j,h))      # only now may a KV page lie there
    V2.U.pend[r]=S.own_mat(P,r,last,t);X.n0+=1;T.ws=max(T.ws,_mx()-base)
    if chk: ok=st.owners();tally('pool: every 1,024 B has one owner after a cut',0,ok);ok or bad.append(('pool owners',r,n))
    return np.concatenate(E)
def matrix(S,r,z): O=G['S158'];return O.own_mat(O.stores(S),r,z,int(O.d170.TT[r])-1)      # the driver's xl_both: no head of this arm has a loss
# ---------------------------------------------------------------- every arm: no FP32 slab
class Gone:
    """stands where the slab was; what the joins write into it nobody reads"""
    def __setitem__(s,k,v): pass
NO=types.SimpleNamespace(xcls=[])
def new_slice(s):
    P,SF=G['P'],G['SF'];assert s.fast_kind=='S2_GGA_PW';sl=dict(S={},Q={},n=0);mode=torch.zeros(P.MF,dtype=torch.int32,device=s.dev);z=lambda *n,t=torch.float32:torch.zeros(P.MF,*n,dtype=t,device=s.dev);u8=torch.uint8
    for j in range(len(s.gdn)):
        L=s.lay[j]
        if T.joint: st=T.st;d=dict(codes=st.reg[j],aux=st.reg16[j],**st.q[j])
        else: d=dict(codes=z(L.NB,t=u8),aux=z(L.NA,t=torch.float16),qp=z(SF.M_PW,L.H,128,t=u8),qps=z(SF.M_PW,L.H),qv=z(SF.M_PW,L.H,128,t=u8),qvs=z(SF.M_PW,L.H))
        d.update(f32=Gone(),mode=mode);sl['S'][j]=d
    T.S=sl['S'];s.slices.append(sl);return sl
def bytes_per_seq(s): return sum(nb+2*na+QB for L in s.lay.values() for _,_,_,nb,na in L.heads)
def bind(g):
    """after PK.bind, before the driver's install()"""
    G.clear();G.update(g);T.joint=False
    if 'S158' in g and hasattr(g['S158'],'menu'): T.joint=True
    elif 'S158' in g: raise RuntimeError('state276: only the state path of state179.py, or a fixed state')
    import pre126,state98f,gdn126s,ls126;G.update(PR=pre126,SF=state98f,P=g['P'])
    if TAP: assert not os.environ.get('RF_SAVE'),'the tap does not keep rows';W9=PK.W9;w0=W9.finish;W9.finish=lambda out:(save(out),w0(out))
    F=state98f.FastStore
    if not ON:
        T.joint=False;f0=F.new_slice
        def tapped(s): sl=f0(s);T.S=sl['S'];return sl
        F.new_slice=tapped;print('[state276] E276=0: the present engine',flush=True);return
    assert F.new_slice.__code__.co_filename.endswith('ls126.py') and os.environ.get('J157_CRC')!='1';F.new_slice,F.bytes_per_seq=new_slice,bytes_per_seq;ls126.lay32=lambda L,d,m:(NO,d);s0=gdn126s.step
    def step(*a,**k):
        if a[6] is NO: assert k['msel']==0;return a[5]      # the launch for rows of mode 0
        return s0(*a,**k)
    gdn126s.step=step
    if not T.joint: return
    assert os.environ.get('E180_FUSE')=='1' and not g['CPUT'],'the pool is served by kern276.py only';import state183,kern276;kern276.same();state183.Q=kern276;state183.fp32=lambda *a,**k:None
    S=g['S158'];G['SW']=S.SW;S.SW.alloc=alloc;S.lossmap=noloss;S.idx=idx;S.convert=convert;global _mx;_mx=torch.cuda.max_memory_allocated;torch.cuda.max_memory_allocated=lambda *a:max(T.pk,_mx(*a))      # convert() measures its workspace: the peak before it is kept
# ---------------------------------------------------------------- after a step
def same(J,r,L):
    PK.same(J,r,L);n=int(L.nc)
    if TAP and (n%TAP==0 or getattr(L,'path',None) and L.path[-1][0]==n): T.crc.setdefault(J.rows[r]['rid'],{})[n]=crcs(J,r,PK.W9.nv(n)//128)
    if not(ON and T.joint): return
    st=T.st;v=(int(st.ver[r]),st.hw[r].tobytes(),L.sb)
    if T.seen.get(r)==v: return
    T.seen[r]=v;b=st.state(r);two=int((st.hw[r]==2).sum());ok=b==L.sb-96+256*two;ok or J.bad.append(('state bytes held and ledger differ',r,n,b,L.sb,two));st.most=max(st.most,(b+int(st.by[r]),L.now()-PK.W9.WIN,two))
def crcs(J,r,nv):
    """[768 heads: codes, scales, queue as the engine orders them within a head] + [K, V of 32 heads: the pages of all blocks that are whole (V: nv)]; the same numbers in both engines"""
    st=J.ov;O=G.get('S158');P=[(T.eng.state_store.lay,T.S)] if not hasattr(O,'stores') else O.stores(T.S);o=np.zeros(NL*HH+64,np.uint32);cpu=lambda x:x.contiguous().view(torch.uint8).cpu().numpy();PR=G['PR']
    for j in range(NL):
        at=O.X.at[j][r].tolist() if len(P)>1 else [0]*HH
        for k in set(at):
            L,d=P[k][0][j],P[k][1][j];q=[cpu(d[n][r].transpose(0,1)) for n in('qp','qps','qv','qvs')];cr,ar=d['codes'][r],d['aux'][r]
            for b,(hs,ci,ai) in PR._plan(L,cr.device).items():
                c,a=cpu(cr[ci]),cpu(ar[ai])
                for i,h in enumerate(hs.tolist()):
                    if at[h]!=k: continue
                    z=zlib.crc32(a[i].tobytes(),zlib.crc32(c[i].tobytes()))
                    for x in q: z=zlib.crc32(x[h].tobytes(),z)
                    o[HH*j+h]=z
    for ro in(0,1):
        for l in range(st.A):
            for h in range(PK.H):
                n,w=int(st.n[l,r,h,ro]),int(st.w[l,r,h,ro]);n=min(n,nv) if ro else n
                if n: e=st.t(st.h[l,r,h,:n,6*ro:6*ro+6]);o[NL*HH+32*ro+PK.H*l+h]=zlib.crc32(cpu(st.S[e[:,4]]).tobytes(),zlib.crc32(cpu(st.C[e[:,:w]]).tobytes()))
    return o
def save(out):
    k=[(i,n) for i,d in T.crc.items() for n in sorted(d)];np.savez_compressed(out+'.crc276.npz',rid=np.array([i for i,_ in k]),n=np.array([n for _,n in k]),crc=np.stack([T.crc[i][n] for i,n in k]));print(f'[state276] tap: {len(k)} looks at {len(T.crc)} texts',flush=True)
def finish(out):
    """the driver's end, after PK.finish"""
    if not ON: return
    m=2**20;st=T.st;h=st.held()
    if not T.joint: b=sum(x.numel()*x.element_size() for d in T.S.values() for x in d.values() if torch.is_tensor(x) and x.dim()>1);print(f'[state276] fixed state: allocated {b/m:.1f} MiB for {st.rows} texts = {b//st.rows} B a text (its ledger less 96 B of counters); KV pool {h["pools"]/m:.1f} MiB, least free pages {st.low}; no workspace, no cut; exact FP32 slab of {st.rows*SLAB/m:.1f} MiB not allocated',flush=True);return
    a,b,two=st.most;print(f'[state276] state and KV in one pool of {h["pools"]/m:.1f} MiB (8-bit regions {st.HF*FR/m:.1f}, common KV pages {(st.nF-st.HF)*FR/m:.1f}) + queues {h["queue"]/m:.1f} MiB, {st.rows} texts; workspace of a cut {T.ws/m:.1f} MiB (largest of {T.ncut}); least free common pages (code, side) {st.low} of {list(st.cap)}; pages lent to another text {st.lent}, moved back {st.moved}; most held by one text {a} B, its ledger without the window {b} B, {two} heads at 2 bit x 256 B = {two*256}',flush=True)
# ---------------------------------------------------------------- into the driver
REP=(("PK.bind(globals())\n","PK.bind(globals());import state276 as Z6;Z6.bind(globals())\n"),("J.ov=PK.make(globals(),eng,rows)","J.ov=Z6.make(globals(),eng,rows)"),("PK.same(J,r,L);","Z6.same(J,r,L);"),("    PK.finish(out)\n","    PK.finish(out);Z6.finish(out)\n"))
CUT=(("k=max(a0,n0);L=J.led[r];c=dq and (CHK or r==0)\n","k=max(a0,n0);L=J.led[r];c=dq and (CHK or r==0);ce=conv(s,sl,r,cx,int(sl.lens[r])) if cx else None\n"),("e=conv(s,sl,r,cx,int(sl.lens[r]));print(f'[j107]","e=ce;print(f'[j107]"),("def xl_both(S,r,z,on=None):\n","def xl_both(S,r,z,on=None):\n    return Z6.matrix(S,r,z)\n"))
def adapt(s):
    j='state179 as S158' in s
    for a,b in REP+(CUT if j and ON else ()): assert s.count(a)==1,('state276: not a driver of pkv179k.adapt()',s.count(a),a[:90]);s=s.replace(a,b)
    return s
