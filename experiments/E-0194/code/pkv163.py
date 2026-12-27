"""pkv163.py (step 163): packed KV store with a width PER 128-TOKEN BLOCK of a row (4, 3, signed 2 bit), lowered in place; takes the place of the BF16 'second arena' J.ov of the joint144.py family (joint144 .. joint161). Nothing existing is edited: adapt(text) changes a driver's text at run time.
LAYOUT  three pools of equal pages, the same page numbers for K and V of all 8 layers, so ONE table serves the store:
   code page   4,096 int32 a layer and role = 1 bit a value of a block (4 heads x 128 x 256): a block at width w holds w of them
   side page   4,096 B a layer and role: 4 / 3 bit: BF16 max, min a group of 128 (K: channel; V: token x 2). signed 2 bit: FP16 step, offset a row (K: channel; V: token) and, V only, the FP16 scale a channel
   extra page  1,024 B a layer, K only, signed 2 bit only: FP16 scale a token
  bytes of a block, K + V, 8 layers: w x 262,144 + 65,536 (+ 8,192 signed) = 1,114,112 | 851,968 | 598,016 = the ledger's, no padding
  Lowering frees exactly one code page a bit, into a pool any row can take from: pages are of one size, nothing is ever moved, no fragment can arise (what is free is always usable). The codes of the new width are written over the pages the block keeps.
  Within a block the words are engine93hq.qpack's (3 bit: bit planes), cut into w pages along the packed axis: K word i of channel d = page[i >> 2], word 4 (256 h + d) + (i & 3); V word i of token t = page[i >> 3], word 8 (128 h + t) + (i & 7)
  Not in the ledger, told by report(): table 32 B a block; sign patterns of the signed code 512 B a block (they could be drawn again from the block's key)
API     st = Store(layers, rows, blocks, (code, side, extra pages), dev)
   st.put(role, layers, r, b, w, X) new blocks from exact values  |  st.put2(...) signed code  |  st.lower(r, b, w) table + pages, then put codes  |  st.get(role, layers, r, a, b) decoded BF16
   st.reset(r)  clear a row, all its pages go back (SLOT REFILL: before the next join; J.led[r], J.a2[r], J.sh are the driver's to renew). refill162.py's own line 'for a in J.ov.values(): a[0][r]=0;a[1][r]=0' does it as it stands
   needs(L, p, end)  most pages a row ever holds under its ledger;  capacity(list of needs, slots) = pages that serve any `slots` of them at once
   adapt(text)  driver text -> the same driver on this store   bind(g)  puts oget, hput, hdown, write, attend of this store into the driver's names
ENV     PKV163=1 | 0 (joint163.py: 0 = the driver as it is)   PKV163_ROUND=1 (default) kernel rounds 4 / 3 bit values to BF16 as the BF16 store holds them | 0 folded, as attn126c.py"""
import os,numpy as np,torch
H,D,BF,F16,I32,I16=4,256,torch.bfloat16,torch.float16,torch.int32,torch.int16
A8=8;CP,SP,XP=2*4*4096*A8,2*4096*A8,1024*A8      # bytes of a page number over 8 layers (K + V; extra: K)
bb=lambda w:w*CP+SP+(XP if w==2 else 0)
assert (bb(4),bb(3),bb(2))==(1114112,851968,598016)
G={}      # names of the driver: Q (engine93hq), kvarn, signs, EF
# ---------------------------------------------------------------- codes
def words2(q):
    """[.., n] values 0 .. 3 -> int32 [.., n / 16], value i at bit 2 i"""
    q=q.to(I32).reshape(*q.shape[:-1],-1,16);return (q<<(torch.arange(16,device=q.device,dtype=I32)*2)).sum(-1,dtype=I32)
def vals2(c): return ((c[...,None]>>(torch.arange(16,device=c.device,dtype=I32)*2))&3).flatten(-2).float()
def bits(d):
    """signs [u, 1, 1, D] -> int32 [u, 8], bit = 1 where the sign is -1"""
    n=(d.reshape(-1,8,32)<0).to(I32);return (n<<torch.arange(32,device=d.device,dtype=I32)).sum(-1,dtype=I32)
def sgn(s): return 1.-2.*((s[...,None]>>torch.arange(32,device=s.device,dtype=I32))&1).flatten(-2).float()      # [.., 8] -> [.., D] of +-1
def rot(x,d): h=G['EF'].HP.hadamard(D,x.device).float();return ((x.float()@h)*d)@h      # = joint144.enc's r
def scode(x,role,slope):
    """joint144.slope1f (slope) or kvarn.codec, line by line, but -> codes 0 .. 3 and the three FP16 vectors the value is made from. x [n, 128, D] in the signed basis"""
    t=x.float().reshape(-1,128,D);t=t.transpose(1,2) if role=='K' else t;b,sc,sr=G['kvarn'].varn(t);lo,hi=b.amin(2,keepdim=True),b.amax(2,keepdim=True);s=((hi-lo)/3).clamp_min(1e-10);q=((b-lo)/s).round().clamp(0,3)
    if not slope: return q,(sr*s).half(),(sr*lo).half(),sc.half()
    c=sc.half().float();u=q*(s*sr)+lo*sr;m=u.mean(2,keepdim=True);ct=lambda z:z-z.mean(2,keepdim=True);T=ct(t);g=lambda z:(ct(z)*T).sum(2,keepdim=True);a=((g(t)-g(m*c))/g((u-m)*c).clamp_min(1e-10)).clamp(.5,2.);return q,(a*s*sr).half(),(a*lo*sr+(1-a)*m).half(),sc.half()
def value2(q,f1,f2,sc,role,d,u):
    """-> [u, heads, 128, D] BF16"""
    y=(q*f1.float()+f2.float())*sc.float();return rot((y.transpose(1,2) if role=='K' else y).reshape(u,H,128,D),d).to(BF)
def enc2(X,role,keys,slope):
    """X [units, heads, 128, D] -> (codes, side, extra, sign words) of the units, and their values = joint144.enc(X, role, keys, slope1f | None)"""
    u=X.shape[0];d=torch.cat([G['signs'](k,X.device) for k in keys]);q,f1,f2,sc=scode(rot(X,d).reshape(u*H,128,D),role,slope);Y=value2(q,f1,f2,sc,role,d,u);v=lambda z:z.reshape(u,-1)
    return (words2(q).reshape(u,H,D if role=='K' else 128,-1),torch.cat([v(f1),v(f2)]+([] if role=='K' else [v(sc)]),1).view(I16),v(sc).view(I16) if role=='K' else None,bits(d)),Y
def packw(x,role,w):
    """x [.., 128 n, D] BF16 -> qpack's words, max, min along the packed axis"""
    return G['Q'].qpack((x.transpose(-1,-2) if role=='K' else x).contiguous(),w)
# ---------------------------------------------------------------- the store
class Full(RuntimeError): pass
class Clear:
    def __init__(s,st): s.st=st
    def __getitem__(s,z): return s
    def __setitem__(s,r,v): assert isinstance(r,int) and v==0,'only: clear a row';s.st.reset(r)
class Store:
    def __init__(s,layers,rows,blocks,cap,dev):
        s.layers=list(layers);s.li={i:a for a,i in enumerate(s.layers)};A=len(s.layers);s.rows,s.NB,s.cap,s.dev=rows,blocks,tuple(map(int,cap)),dev;c,d,x=(max(1,v) for v in s.cap);z=lambda *n,t=I32:torch.zeros(*n,dtype=t,device=dev)
        s.C={r:z(A,c,4096) for r in 'KV'};s.S={r:z(A,d,2048,t=I16) for r in 'KV'};s.X=z(A,x,512,t=I16);s.tab=z(rows,blocks,8);s.sg={r:z(A,rows,blocks,8) for r in 'KV'}      # table entry: width (0 none), 4 code pages, side page, extra page, 0
        s.h=np.zeros((rows,blocks,8),np.int32);s.free=[list(range(v))[::-1] for v in s.cap];s.by=np.zeros(rows,np.int64);s.low=[len(f) for f in s.free];s.ver=np.zeros(rows,np.int64);s.seen={};s.pu=(2*4*4096*A,2*4096*A,1024*A)
    def __iter__(s): return iter(s.layers)
    def __len__(s): return len(s.layers)
    def values(s): return [Clear(s)]      # refill162.renew: for a in J.ov.values(): a[0][r] = 0; a[1][r] = 0
    def ints(s,x): return torch.as_tensor(np.ascontiguousarray(x),dtype=torch.long).to(s.dev)
    def la(s,L): return torch.tensor([s.li[i] for i in L],device=s.dev)
    # -- pages
    def _take(s,k,n):
        f=s.free[k]
        if len(f)<n: raise Full(f'packed KV store full: {("code","side","extra")[k]} pages {s.cap}, free {[len(q) for q in s.free]}, wanted {n}')
        o=[f.pop() for _ in range(n)];s.low[k]=min(s.low[k],len(f));return o
    def _sync(s,r,a,b): s.tab[r,a:b].copy_(torch.from_numpy(s.h[r,a:b].copy()));s.ver[r]+=1
    def _count(s,r): h=s.h[r];w=h[:,0];s.by[r]=int(w.sum())*s.pu[0]+int((w>0).sum())*s.pu[1]+int((w==2).sum())*s.pu[2]
    def ensure(s,r,b,n,w):
        """blocks b .. b + n - 1 at width w: taken on the first call (one layer and role after the other writes them)"""
        assert w in(2,3,4) and 0<=b and b+n<=s.NB,(r,b,n,w,s.NB);h=s.h[r,b:b+n]
        if (h[:,0]==w).all(): return
        assert not h[:,0].any(),('block written twice at two widths',r,b,h[:,0].tolist(),w)
        if len(s.free[0])<n*w or len(s.free[1])<n or w==2 and len(s.free[2])<n: s._take(0 if len(s.free[0])<n*w else 1 if len(s.free[1])<n else 2,n*w)      # raises before anything is taken
        for e in h: e[1:1+w]=s._take(0,w);e[5]=s._take(1,1)[0];e[6]=s._take(2,1)[0] if w==2 else 0;e[0]=w
        s._count(r);s._sync(r,b,b+n)
    def lower(s,r,b,w):
        """block b to width w: keeps its first w code pages and the side page, gives the others back. The caller writes the codes of ALL layers and roles next"""
        e=s.h[r,b];o=int(e[0]);assert 2<=w<o,('not lower',r,b,o,w)
        if w==2: e[6]=s._take(2,1)[0]
        s.free[0]+=[int(p) for p in e[1+w:1+o]];e[1+w:5]=0;e[0]=w;s._count(r);s._sync(r,b,b+1)
    def reset(s,r):
        """row r is empty again, its pages are free"""
        for e in s.h[r]:
            w=int(e[0])
            if w: s.free[0]+=[int(p) for p in e[1:1+w]];s.free[1].append(int(e[5]));w==2 and s.free[2].append(int(e[6]))
        s.h[r]=0;s._count(r);s._sync(r,0,s.NB)
    def width(s,r): return s.h[r,:,0]
    # -- values
    def _write(s,role,L,r,b,n,w,c,side,extra=None,sign=None):
        """c [layers, n, heads, rows, words]; side int16 [layers, n, 2048]"""
        a=s.la(L);A=len(L);h=s.h[r,b:b+n];k=4 if role=='K' else 8;s.C[role][a[:,None,None],s.ints(h[:,1:1+w])[None]]=c.reshape(A,n,H,-1,w,k).permute(0,1,4,2,3,5).reshape(A,n,w,4096);s.S[role][a[:,None],s.ints(h[:,5])[None]]=side
        if w==2:
            s.sg[role][a[:,None],r,torch.arange(b,b+n,device=s.dev)[None]]=sign
            if role=='K': s.X[a[:,None],s.ints(h[:,6])[None]]=extra
    def codes(s,role,L,r,b,x,w):
        """x [layers, heads, 128 n, D] BF16 -> min / max codes at w bits (3, 4) of blocks b .. ; the blocks have that width already"""
        A,_,T,_=x.shape;n=T//128;assert (s.h[r,b:b+n,0]==w).all();c,mx,mn=packw(x,role,w);g=lambda z:z.reshape(A,H,D,n).permute(0,3,1,2).reshape(A,n,1024) if role=='K' else z.reshape(A,H,n,256).transpose(1,2).reshape(A,n,1024)
        c=c.reshape(A,H,D,n,4*w).permute(0,3,1,2,4) if role=='K' else c.reshape(A,H,n,128,8*w).transpose(1,2);s._write(role,L,r,b,n,w,c,torch.cat([g(mx),g(mn)],2).contiguous().view(I16))
    def put(s,role,L,r,b,w,x): s.ensure(r,b,x.shape[2]//128,w);s.codes(role,L,r,b,x,w)
    def codes2(s,role,L,r,b,p):
        """p = enc2's codes, units in the order (layer, block)"""
        A=len(L);n=p[0].shape[0]//A;v=lambda z:z.reshape(A,n,*z.shape[1:]);assert (s.h[r,b:b+n,0]==2).all();s._write(role,L,r,b,n,2,v(p[0]),v(p[1]),None if p[2] is None else v(p[2]),v(p[3]))
    def put2(s,role,L,r,b,X,keys,slope=False):
        """X [layers x n, heads, 128, D] -> signed code; -> values"""
        p,Y=enc2(X,role,keys,slope);s.ensure(r,b,X.shape[0]//len(L),2);s.codes2(role,L,r,b,p);return Y
    def get(s,role,L,r,a,b):
        """-> BF16 [layers, heads, 128 (b - a), D]; a block that is not there = 0"""
        A=len(L);o=torch.zeros(A,max(0,b-a),H,128,D,dtype=BF,device=s.dev);w=s.h[r,a:b,0];la=s.la(L)
        for v in(4,3,2):
            z=np.nonzero(w==v)[0]
            if not len(z): continue
            h=s.h[r,a+z];n=len(z);c=s.C[role][la[:,None,None],s.ints(h[:,1:1+v])[None]].reshape(A,n,v,H,-1,4 if role=='K' else 8).permute(0,1,3,4,2,5).flatten(4).contiguous();q=s.S[role][la[:,None],s.ints(h[:,5])[None]]
            if v>2: m=q.view(BF).reshape(A,n,2,H,-1,1 if role=='K' else 2);y=G['Q'].qunpack(c,m[:,:,0].contiguous(),m[:,:,1].contiguous(),v);y=y.transpose(-1,-2) if role=='K' else y
            else:
                f=q.view(F16);R=D if role=='K' else 128;f1,f2=(f[:,:,k*H*R:(k+1)*H*R].reshape(-1,R,1) for k in(0,1));sc=s.X[la[:,None],s.ints(h[:,6])[None]].view(F16).reshape(-1,1,128) if role=='K' else f[:,:,1024:].reshape(-1,1,D)
                d=sgn(s.sg[role][la[:,None],r,s.ints(a+z)[None]]).reshape(-1,1,1,D);y=value2(vals2(c).reshape(A*n*H,R,-1),f1,f2,sc,role,d,A*n).reshape(A,n,H,128,D)
            o[:,s.ints(z)]=y
        return o.transpose(1,2).flatten(2,3)
    # -- bytes
    def held(s): return dict(pools=sum(c*u for c,u in zip(s.cap,s.pu)),used=int(s.by.sum()),table=s.tab.numel()*4,signs=sum(x.numel()*4 for x in s.sg.values()))
    def real(s): return sum(x.numel()*x.element_size() for x in(*s.C.values(),*s.S.values(),s.X))
    def audit(s):
        """every page belongs to exactly one block or is free; bytes counted anew"""
        u=[[],[],[]]
        for r in range(s.rows):
            for e in s.h[r][s.h[r,:,0]>0]: w=int(e[0]);u[0]+=e[1:1+w].tolist();u[1].append(int(e[5]));w==2 and u[2].append(int(e[6]));assert not e[1+w:5].any()
        assert all(sorted(a+f)==list(range(c)) for a,f,c in zip(u,s.free,s.cap)),'pages lost or used twice';assert int(s.by.sum())==sum(len(a)*p for a,p in zip(u,s.pu));assert torch.equal(s.tab.cpu(),torch.from_numpy(s.h));return [len(a) for a in u]
    def report(s):
        h=s.held();m=2**20;print(f'[pkv163] packed store: pools {h["pools"]/m:.1f} MiB for {s.rows} rows ({h["pools"]/s.rows/m:.2f} a row), least free pages (code, side, extra) {s.low} of {list(s.cap)}; held now {h["used"]/m:.1f} MiB; beside it table {h["table"]/m:.2f}, signs {h["signs"]/m:.2f} MiB; the BF16 arena would be {s.rows*s.NB*128*32768/m:.0f} MiB',flush=True);return h
# ---------------------------------------------------------------- how many pages
tgt=lambda n:(n-128)//128 if n>128 else 0
def needs(L,p,end):
    """L = a fresh ledger row (Row / Tab, its prompt's blocks in it); most (code, side, extra) pages up to end cached tokens. Order as in the adapted driver: old blocks go down first, then the new one comes in"""
    c=lambda b:np.array([sum(b),len(b),b.count(2)]);m=c(L.b)
    if p in getattr(L,'tab',{}): L.act(p);m=np.maximum(m,c(L.b))
    try:
        for n in range(128*(p//128+1),end+1,128):
            k=tgt(n)-len(L.b)
            if k<=0: continue
            o=len(L.b);L.add(k,n);x=c(L.b);m=np.maximum(m,x);w=getattr(L,'wn',None)
            if L.h: m=np.maximum(m,x+np.array([sum(w-v for v in L.b[o:]),0,0]))      # a new block that goes down at once
    except AssertionError as e: print('[pkv163] the ledger stops this row at',n,'tokens:',str(e)[:120],flush=True)
    return m
def capacity(ns,slots): a=np.sort(np.array(ns),0)[::-1][:slots];return tuple(int(v) for v in a.sum(0))
# ---------------------------------------------------------------- into the driver
def names(g): G.update(Q=g['Q'],kvarn=g['kvarn'],signs=g['signs'],EF=g['EF'])
def make(g,eng,rows):
    """called where the BF16 arena was made"""
    names(g);J,P=g['J'],g['P'];ok=set(g['HK'])|{'SPs'};X=g['RF'].rows if 'RF' in g else rows      # with refill: every row that will ever sit in a slot
    def need(x):
        k,m,p=x['meta']['j'],x['meta']['M'],len(x['prompt_ids']);assert k in ok,('kind without a packed path',k);return needs(g['TAB'](tgt(p),m,p,x['meta']['tab']) if k=='Tab' else g['Row'](k,tgt(p),m,p),p,p+x['n_end'])
    ns=[need(x) for x in X];st=Store(eng.att,g['EF'].MF,J.T2//128,capacity(ns,g['EF'].MF),eng.dev);h=st.held();assert st.real()==h['pools'] and st.pu==(CP,SP,XP)
    slim(P);f0=J.f0      # the engine's own 3-bit arena is not used by these rows; its function is only asked about rows without a block
    J.f0=lambda q,Ly,meta,done,*a:f0(q,Ly,meta,torch.where(J.a2[:len(done)]>0,0,done),*a)
    print(f'[pkv163] packed KV store with a width a block: {J.T2} tokens a row, pages {st.cap}, {h["pools"]/2**30:.3f} GiB in place of {g["EF"].MF*32768*J.T2/2**30:.1f} GiB BF16; round {os.environ.get("PKV163_ROUND","1")}; the engine\'s 3-bit arena is cut to 1024 tokens a row',flush=True);return st
def slim(P):
    i0=P.ArenaLayer.__init__
    if getattr(i0,'p163',0): return
    def init(s,eng,li,Tcap): i0(s,eng,li,min(Tcap,1024));s.Tcap=Tcap
    init.p163=1;P.ArenaLayer.__init__=init
def nopack(s,sl):
    """in place of the engine's flush into its 3-bit arena: only the count of packed tokens"""
    for r,it in enumerate(sl.items):
        if it is not None: sl.done[r]=max(sl.done.get(r,0),s._target(int(sl.lens[r])))
def same(J,r,L):
    st=J.ov;v=(int(st.ver[r]),len(L.b),sum(L.b))
    if st.seen.get(r)==v: return
    st.seen[r]=v;w=st.width(r);ok=w[:len(L.b)].tolist()==list(L.b) and not w[len(L.b):].any() and int(st.by[r])==sum(bb(x) for x in L.b);ok or J.bad.append(('ledger and packed store differ',r,len(L.b),int(st.by[r]),sum(bb(x) for x in L.b)))
def bind(g):
    names(g);J=g['J'];tally,rel,key,FQ,MG,enc,direct=(g[k] for k in('tally','rel','key','FQ','MG','enc','direct'))
    def oget(li,r,role,a,b): return J.ov.get(role,[li],r,a,b)[0]
    def oput(*a): raise RuntimeError('pkv163: decoded values are not stored')
    def hput(r,i,role,b,X,w,chk):
        """= joint144.hput"""
        J.ov.put(role,[i],r,b,w,X[None])
        if not(chk or g['CHK']): return
        y=FQ(X,role,w).to(BF)
        if chk: ok=torch.equal(oget(i,r,role,b,b+X.shape[1]//128),y);tally(f'HK new block {role} at {w} bit: stored = drv3.fq of the exact block',rel(y,X),ok);ok or J.bad.append(('HK new block',r,i,role,b))
        if g['CHK']:
            for q in range(X.shape[1]//128): assert (r,i,role,b+q) not in J.sh;J.sh[r,i,role,b+q]=y[:,q*128:q*128+128].clone()
    def hdown(s,r,b,w,chk):
        """= joint144.hdown: K and V are both coded before the block's pages change"""
        st=J.ov;j=J.led[r].j;sg=w==2;C=g['CHK'];Z={};A=len(s.att)
        near=[b+d for d in(-1,1) if 0<=b+d<st.NB and st.h[r,b+d,0]] if chk else []
        for role in 'KV':
            X=st.get(role,s.att,r,b,b+1);ks=[key(r,i,role,b) for i in s.att]
            if sg: p,Y=enc2(X,role,ks,g['CVT']=='slope')
            else: p=torch.stack([MG(x,role) for x in X]);Y=torch.stack([FQ(x,role,w).to(BF) for x in p])
            Z[role]=(X,ks,p,Y,[st.get(role,s.att,r,n,n+1) for n in near])
        st.lower(r,b,w)
        for role,(X,ks,p,Y,n0) in Z.items():
            st.codes2(role,s.att,r,b,p) if sg else st.codes(role,s.att,r,b,p,w)
            u,v=X.float(),Y.float();q=J.pq.setdefault((j,role,w),torch.zeros(3,device=X.device,dtype=torch.float64));q+=torch.stack([(u-v).square().sum(),(u*v).sum(),u.square().sum()])
            if C:
                ok=all(torch.equal(x,J.sh[r,i,role,b]) for i,x in zip(s.att,X));tally(f'HK stored {role} before a lowering = what was written last',0,ok);ok or J.bad.append(('HK chain',r,role,b))
                for i,y in zip(s.att,Y): J.sh[r,i,role,b]=y.clone()
        if not chk: return
        for role,(X,ks,p,Y,n0) in Z.items():      # after both roles are written: a page of one role cannot have hit the other
            R=enc(X,role,ks,g['slope1f'] if g['CVT']=='slope' else None) if sg else Y;Y_=st.get(role,s.att,r,b,b+1);nb=all(torch.equal(x,st.get(role,s.att,r,n,n+1)) for x,n in zip(n0,near));ok=torch.equal(Y_,Y) and torch.equal(Y,R);tally(f'HK block to {w} bit {role}: stored = coded values, neighbours untouched',rel(Y_,X),ok and nb);ok&=nb
            if sg: e=rel(Y_,direct(X,role,ks));tally(f'HK 3 -> 2 bit {role}: distance from kvarn.signed of the same values (slope one)',e);ok&=bool(e<.5)
            ok or J.bad.append(('HK lowering',r,role,b,w))
    def write(att,r,role,b,X,chk,what,at=None):
        """= joint144.write (SPs rows)"""
        at=b if at is None else at;n=X.shape[2]//128;U=X.reshape(len(att),H,n,128,D).transpose(1,2).flatten(0,1);ks=[key(r,i,role,b+q) for i in att for q in range(n)];J.ov.put2(role,att,r,at,U,ks)
        if chk:
            W=direct(U,role,ks);Y=J.ov.get(role,att,r,at,at+n).reshape(len(att),H,n,128,D).transpose(1,2).flatten(0,1);e=rel(Y,W);tally(f'{what} {role}: stored = kvarn.signed of the exact block',e,torch.equal(Y,W));tally(f'{what} {role}: error of the code against the exact block',rel(Y,U))
            if not e<.02: J.bad.append(('signed code',what,r,role,b,float(e)))
    def attend(qr,Ly,meta,done,lens,sc,nsp_in): import attn163;return attn163.attend(g,qr,Ly,done,lens,sc,nsp_in)
    g.update(oget=oget,oput=oput,hput=hput,hdown=hdown,write=write,attend=attend)
REP=(("J.ov={i:tuple(torch.zeros(EF.MF,H*D*J.T2*2,dtype=torch.uint8,device=dev) for _ in 'KV') for i in eng.att};J.a2=torch.zeros(EF.MF,dtype=torch.long,device=dev)","J.a2=torch.zeros(EF.MF,dtype=torch.long,device=dev);J.ov=PK.make(globals(),eng,rows)"),
    ("print(f'[j107] second arena: BF16, {J.T2} tokens a row, {EF.MF*16*2*H*D*J.T2/2**30:.1f} GiB (true bytes are in the ledger)',flush=True);",""),
    ("# ---------------------------------------------------------------- driver\n","import pkv163 as PK;PK.bind(globals())\n# ---------------------------------------------------------------- driver\n"),
    ("        P0(s,sl)\n","        PK.nopack(s,sl)\n"),
    ("            if a1>k:\n                p=torch.arange(k*128,","            if L.h: [hdown(s,r,z,w,CHK or r==0) for z,w in L.ev if z<k];L.ev=[(z,w) for z,w in L.ev if z>=k]      # old blocks first: what is held never passes the ledger\n            if a1>k:\n                p=torch.arange(k*128,"),
    ("n=int(sl.lens[r]);b=L.now();","n=int(sl.lens[r]);b=L.now();PK.same(J,r,L);"))
def adapt(s):
    for a,b in REP: assert s.count(a)==1,('pkv163: this text is not of the joint144 family',s.count(a),a[:90]);s=s.replace(a,b)
    return s
on=lambda:os.environ.get('PKV163','1')=='1'
