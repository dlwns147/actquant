"""pkv164.py (step 164): packed KV store with ONE WIDTH PER KV UNIT. Unit = the K or the V of one KV head of one attention layer (8 x 4 x 2 = 64 units); all stored blocks of a unit and every later one have the unit's width: 4, 3 or signed 2 bit. Takes the place of the BF16 arena J.ov under joint164.py (its text is changed at run time by adapt(); nothing existing is edited). Codes, rounding and sign patterns = pkv163.py's (imported)
LAYOUT  three pools shared by all rows, layers, heads and both roles. A page belongs to one unit's block of 128 tokens:
   code page   1,024 int32 = 4,096 B = 1 bit a value (128 tokens x 256 channels): a block at width w has w of them. K word i of channel d = page[i >> 2], word 4 d + (i & 3); V word i of token t = page[i >> 3], word 8 t + (i & 7)
   side page   1,024 B: 4 / 3 bit BF16 max, min a group of 128 (K: channel; V: token x 2); signed 2 bit FP16 step, offset (K: channel; V: token) and, V only, the scale a channel
   extra page  256 B, signed K only: FP16 scale a token
  bytes of a unit's block: w x 4,096 + 1,024 (+ 256 signed K) = 17,408 | 13,312 | K 9,472, V 9,216 = the ledger's (joint164.KVB), no padding
  Lowering a unit by one bit frees one code page a block, usable at once by any unit of any row; nothing is moved and no fragment can arise. A larger page (several blocks) would leave a part-filled page in each of the 64 units; a smaller one only makes the table longer.
  Not in the ledger, told by report(): table 48 B a block, head and layer = 1,536 B a block of all units, widths 256 B a row, sign patterns 512 B a block
LOWERING  the whole history of the unit, in pieces of PKV164_CHUNK unit-blocks (default 64; results do not depend on it): decode a piece, code it, write it over the pages it keeps. No page is taken for it (signed K: its extra page of 256 B, which the freed code page more than pays). The width in the table changes after the last piece, between two steps of the engine.
  Old blocks go down BEFORE a new block is written and the new block passes through its widths in memory, so what is held never passes the ledger.
API     st = Store(layers, rows, blocks, (code, side, extra pages), dev)
   st.put(r, role, items, b.., w, codes)  st.lower(r, role, units, w, key)  st.get(role, layer, r, a, b) decoded BF16   st.reset(r) clear a row (slot refill; 'for a in J.ov.values(): a[0][r]=0;a[1][r]=0' does it)
   needs(L, p, end), capacity(needs, slots)   adapt(text), bind(g)
ENV     PKV164_ROUND=1 (default) | 0 as PKV163_ROUND;  PKV164_CHUNK"""
import os,numpy as np,torch
import pkv163 as K3
from pkv163 import H,D,BF,F16,I32,I16,words2,vals2,bits,sgn,scode,Full,Clear,capacity,tgt,nopack,slim
CP,SP,XP=4096,1024,256
ub=lambda role,w:w*CP+SP+(XP if w==2 and role=='K' else 0)
assert [ub('K',w) for w in(4,3,2)]+[ub('V',2)]==[17408,13312,9472,9216]
CH=lambda:int(os.environ.get('PKV164_CHUNK','64'))
RO={'K':0,'V':1}
# ---------------------------------------------------------------- codes of items [m, 128, D], one item = one unit's block
def rot(x,d):
    """pkv163.rot in fixed pieces of 32 items (8 blocks x 4 heads, as the drivers call it), so that the matrix product and its last digits do not depend on how many come"""
    m=len(x);o=[]
    for a in range(0,m,32):
        u,v=x[a:a+32],d[a:a+32];n=len(u)
        if n<32: u,v=torch.cat([u,u[:1].expand(32-n,-1,-1)]),torch.cat([v,v[:1].expand(32-n,-1,-1)])
        o.append(K3.rot(u.reshape(8,4,128,D),v.reshape(8,4,1,D)).reshape(32,128,D)[:n])
    return torch.cat(o)
def cut(c,role): m,k=len(c),4 if role=='K' else 8;w=c.shape[-1]//k;return c.reshape(m,-1,w,k).permute(0,2,1,3).reshape(m,w,1024)      # words along the packed axis -> pages
def enc(x,role,w):
    """min / max codes at 4, 3 bit -> pages [m, w, 1024], side [m, 512], None"""
    m=len(x);c,mx,mn=K3.packw(x,role,w);return cut(c,role),torch.cat([mx.reshape(m,256),mn.reshape(m,256)],1).contiguous().view(I16),None
def enc2(x,role,d,slope):
    """signed code; d [m, 1, D] signs -> pages, side, extra, values"""
    m=len(x);q,f1,f2,sc=scode(rot(x,d),role,slope);v=lambda z:z.reshape(m,-1);return cut(words2(q),role),torch.cat([v(f1),v(f2)]+([] if role=='K' else [v(sc)]),1).contiguous().view(I16),v(sc).contiguous().view(I16) if role=='K' else None,val2(q,f1,f2,sc,role,d)
def val2(q,f1,f2,sc,role,d): y=(q*f1.float()+f2.float())*sc.float();return rot(y.transpose(1,2) if role=='K' else y,d).to(BF)
def dec(c,side,extra,role,w,d):
    m=len(c);k=4 if role=='K' else 8;R=D if role=='K' else 128;c=c.reshape(m,w,R,k).permute(0,2,1,3).reshape(m,R,w*k).contiguous()
    if w>2: s=side.view(BF).reshape(m,2,R,-1);y=K3.G['Q'].qunpack(c,s[:,0].contiguous(),s[:,1].contiguous(),w);return y.transpose(1,2) if role=='K' else y
    f=side.view(F16);return val2(vals2(c),f[:,:R,None],f[:,R:2*R,None],extra.view(F16)[:,None] if role=='K' else f[:,256:][:,None],role,d)
# ---------------------------------------------------------------- the store
class Store:
    def __init__(s,layers,rows,blocks,cap,dev):
        s.layers=list(layers);s.li={i:a for a,i in enumerate(s.layers)};A=s.A=len(s.layers);s.rows,s.NB,s.cap,s.dev=rows,blocks,tuple(map(int,cap)),dev;c,d,x=(max(1,v) for v in s.cap);z=lambda *n,t=I32:torch.zeros(*n,dtype=t,device=dev)
        s.C=z(c,1024);s.S=z(d,512,t=I16);s.X=z(x,128,t=I16);s.tab=z(A,rows,H,blocks,12);s.wt=z(A,rows,H,2);s.sg={r:z(A,rows,blocks,8) for r in 'KV'}      # entry: 4 code pages, side, extra page of K, then of V
        s.h=np.zeros((A,rows,H,blocks,12),np.int32);s.w=np.zeros((A,rows,H,2),np.int32);s.n=np.zeros((A,rows,H,2),np.int32);s.free=[np.arange(v,dtype=np.int32)[::-1].copy() for v in s.cap];s.nf=list(s.cap);s.low=list(s.cap);s.by=np.zeros(rows,np.int64);s.ver=np.zeros(rows,np.int64);s.seen={}
    def __iter__(s): return iter(s.layers)
    def __len__(s): return len(s.layers)
    def values(s): return [Clear(s)]
    def t(s,x): return torch.as_tensor(np.ascontiguousarray(x),dtype=torch.long).to(s.dev)
    # -- pages
    def _take(s,k,n):
        if s.nf[k]<n: raise Full(f'packed KV store full: {("code","side","extra")[k]} pages {s.cap}, free {s.nf}, wanted {n}')
        s.nf[k]-=n;s.low[k]=min(s.low[k],s.nf[k]);return s.free[k][s.nf[k]:s.nf[k]+n].copy()
    def _give(s,k,p): p=np.asarray(p).reshape(-1);s.free[k][s.nf[k]:s.nf[k]+len(p)]=p;s.nf[k]+=len(p)
    def _sync(s,r,a,b): s.tab[:,r,:,a:b].copy_(torch.from_numpy(s.h[:,r,:,a:b].copy()));s.wt[:,r].copy_(torch.from_numpy(s.w[:,r].copy()));s.ver[r]+=1
    def _count(s,r): w,n=s.w[:,r].astype(np.int64),s.n[:,r].astype(np.int64);s.by[r]=int((n*(w*CP+SP*(w>0))).sum()+(n[...,0]*(w[...,0]==2)).sum()*XP)
    def ensure(s,r,role,U,b,n,w):
        """blocks b .. b + n - 1 of units U = [(layer place, head)] at width w, right behind what they hold"""
        o=RO[role];a,h=np.array(U).T;W=s.w[a,r,h,o];c=s.n[a,r,h,o];m=len(U);assert w in(2,3,4) and b+n<=s.NB,(r,b,n,w,s.NB);assert ((c==b)&((W==w)|(c==0))).all(),('a unit has one width and no gaps',r,role,b,w,W.tolist(),c.tolist())
        q=(m*n*w,m*n,m*n if w==2 and o==0 else 0)
        for k in range(3):
            if s.nf[k]<q[k]: s._take(k,q[k])      # raises before anything is taken
        e=np.zeros((m,n,6),np.int32);e[...,:w]=s._take(0,q[0]).reshape(m,n,w);e[...,4]=s._take(1,q[1]).reshape(m,n)
        if q[2]: e[...,5]=s._take(2,q[2]).reshape(m,n)
        s.h[a[:,None],r,h[:,None],np.arange(b,b+n)[None],6*o:6*o+6]=e;s.w[a,r,h,o]=w;s.n[a,r,h,o]=b+n;s._count(r)
    def reset(s,r):
        for o in(0,1):
            for a in range(s.A):
                for h in range(H):
                    n,w=s.n[a,r,h,o],s.w[a,r,h,o]
                    if n: e=s.h[a,r,h,:n,6*o:6*o+6];s._give(0,e[:,:w]);s._give(1,e[:,4]);w==2 and o==0 and s._give(2,e[:,5])
        s.h[:,r]=0;s.w[:,r]=0;s.n[:,r]=0;s._count(r);s._sync(r,0,s.NB)
    # -- values; I = (layer places, heads, blocks), one entry an item
    def ent(s,r,role,I): return s.h[I[0],r,I[1],I[2],6*RO[role]:6*RO[role]+6]
    def sign(s,r,role,I): return sgn(s.sg[role][s.t(I[0]),r,s.t(I[2])])[:,None]
    def items(s,r,role,I,w):
        e=s.ent(r,role,I);p=s.t(e[:,[*range(w),4,5]]);return dec(s.C[p[:,:w]],s.S[p[:,w]],s.X[p[:,w+1]] if w==2 and role=='K' else None,role,w,s.sign(r,role,I) if w==2 else None)
    def store(s,r,role,I,w,c,side,extra,d=None):
        e=s.ent(r,role,I);p=s.t(e[:,[*range(w),4,5]]);s.C[p[:,:w]]=c;s.S[p[:,w]]=side
        if w==2:
            s.sg[role][s.t(I[0]),r,s.t(I[2])]=bits(d)      # the 4 heads of a block share the pattern
            if role=='K': s.X[p[:,w+1]]=extra
    def put(s,r,role,I,w,x,d=None):
        """exact values of items at 4 or 3 bit (pages: ensure)"""
        for a in range(0,len(x),CH()): z=slice(a,a+CH());s.store(r,role,tuple(i[z] for i in I),w,*enc(x[z],role,w))
    def lower(s,r,role,U,w,sign,slope=True,seen=None):
        """units U (all at w + 1) to w, their whole history. sign(I) -> [m, 1, D]; seen(I, values before, values after) for sums and checks"""
        o=RO[role];a,h=np.array(U).T;n=int(s.n[a[0],r,h[0],o]);assert w in(2,3) and (s.n[a,r,h,o]==n).all() and (not n or (s.w[a,r,h,o]==w+1).all()),('not lower',r,role,U,w)
        if not n: return      # nothing stored yet: the first block sets the width
        m=len(U);A=(np.repeat(a,n),np.repeat(h,n),np.tile(np.arange(n),m))
        if w==2 and o==0: s.h[A[0],r,A[1],A[2],5]=s._take(2,m*n)
        for z in range(0,m*n,CH()):
            I=tuple(i[z:z+CH()] for i in A);x=s.items(r,role,I,w+1)
            if w==2: d=sign(I);c,sd,ex,y=enc2(x,role,d,slope)
            else: d=None;x3=K3.G['MG'](x,role);c,sd,ex=enc(x3,role,w);y=None
            s.store(r,role,I,w,c,sd,ex,d)
            if seen: seen(I,x,s.items(r,role,I,w) if y is None else y)
        s._give(0,s.h[A[0],r,A[1],A[2],6*o+w]);s.h[A[0],r,A[1],A[2],6*o+w]=0;s.w[a,r,h,o]=w;s._count(r);s._sync(r,0,n)
    def get(s,role,i,r,a,b):
        """-> BF16 [heads, 128 (b - a), D]; a block that is not there = 0"""
        o=torch.zeros(H,max(0,b-a),128,D,dtype=BF,device=s.dev);l=s.li[i];q=RO[role]
        for h in range(H):
            n=min(b,int(s.n[l,r,h,q]))-a
            if n>0: o[h,:n]=s.items(r,role,(np.full(n,l),np.full(n,h),np.arange(a,a+n)),int(s.w[l,r,h,q]))
        return o.flatten(1,2)
    # -- bytes
    def held(s): return dict(pools=s.cap[0]*CP+s.cap[1]*SP+s.cap[2]*XP,used=int(s.by.sum()),table=(s.tab.numel()+s.wt.numel())*4,signs=sum(x.numel()*4 for x in s.sg.values()))
    def real(s): return sum(x.numel()*x.element_size() for x in(s.C,s.S,s.X))
    def audit(s):
        """every page belongs to exactly one block or is free; bytes counted anew; table on the device = the host's"""
        u=[[],[],[]]
        for o in(0,1):
            for w in(4,3,2):
                for a,r,h in np.argwhere((s.w[...,o]==w)&(s.n[...,o]>0)): e=s.h[a,r,h,:s.n[a,r,h,o],6*o:6*o+6];u[0].append(e[:,:w].reshape(-1));u[1].append(e[:,4]);w==2 and o==0 and u[2].append(e[:,5]);assert not e[:,w:4].any() and not s.h[a,r,h,s.n[a,r,h,o]:,6*o:6*o+6].any()
        u=[np.concatenate(v) if v else np.zeros(0,np.int32) for v in u];assert all(np.array_equal(np.sort(np.concatenate([v,f[:k]])),np.arange(c)) for v,f,k,c in zip(u,s.free,s.nf,s.cap)),'pages lost or used twice';assert int(s.by.sum())==sum(len(v)*p for v,p in zip(u,(CP,SP,XP)));assert np.array_equal(s.tab.cpu().numpy(),s.h) and np.array_equal(s.wt.cpu().numpy(),s.w);return [len(v) for v in u]
    def report(s):
        h=s.held();m=2**20;print(f'[pkv164] packed store, a width a KV unit: pools {h["pools"]/m:.1f} MiB for {s.rows} rows ({h["pools"]/s.rows/m:.2f} a row), least free pages (code, side, extra) {s.low} of {list(s.cap)}; held now {h["used"]/m:.1f} MiB; beside it table {h["table"]/m:.2f}, signs {h["signs"]/m:.2f} MiB; the BF16 arena would be {s.rows*s.NB*128*32768/m:.0f} MiB',flush=True);return h
# ---------------------------------------------------------------- how many pages
def pages(L):
    n=len(L.b)
    if getattr(L,'unit',False): return n*np.array([sum(L.u),64,L.u[:32].count(2)])
    assert all(w==4 for w in L.b),('this store has a width a KV unit: a row that lowers single blocks needs pkv163',L.j);return n*np.array([256,64,0])
def needs(L,p,end):
    """L = a fresh ledger row; most pages it holds up to end cached tokens"""
    m=pages(L)
    if p in getattr(L,'tab',{}): L.act(p);m=np.maximum(m,pages(L))
    try:
        for n in range(128*(p//128+1),end+1,128):
            if tgt(n)>len(L.b): L.add(tgt(n)-len(L.b),n);m=np.maximum(m,pages(L))
    except AssertionError as e:
        if 'needs pkv163' in str(e): raise
        print('[pkv164] the ledger stops this row at',n,'tokens:',str(e)[:120],flush=True)
    return m
# ---------------------------------------------------------------- into the driver
def names(g): K3.names(g);K3.G['MG']=g['MG']
def make(g,eng,rows):
    """called where the BF16 arena was made"""
    names(g);J,P=g['J'],g['P'];X=g['RF'].rows if 'RF' in g else rows
    def need(x):
        k,m,p=x['meta']['j'],x['meta']['M'],len(x['prompt_ids']);assert k in g['HK'],('kind without a packed path',k);return needs(g['TAB'](tgt(p),m,p,x['meta']['tab']) if k=='Tab' else g['Row'](k,tgt(p),m,p),p,p+x['n_end'])
    ns=[need(x) for x in X];st=Store(eng.att,g['EF'].MF,J.T2//128,capacity(ns,g['EF'].MF),eng.dev);h=st.held();assert st.real()==h['pools'] or 0 in st.cap;slim(P);f0=J.f0      # as pkv163.make
    J.f0=lambda q,Ly,meta,done,*a:f0(q,Ly,meta,torch.where(J.a2[:len(done)]>0,0,done),*a)
    print(f'[pkv164] packed KV store with a width a KV unit: {J.T2} tokens a row, pages {st.cap}, {h["pools"]/2**30:.3f} GiB in place of {g["EF"].MF*32768*J.T2/2**30:.1f} GiB BF16; round {os.environ.get("PKV164_ROUND","1")}, pieces of {CH()}; the engine\'s 3-bit arena is cut to 1024 tokens a row',flush=True);return st
def uw(L): return L.u if getattr(L,'unit',False) else [4]*64
def same(J,r,L):
    """ledger = store, every step"""
    st=J.ov;v=(int(st.ver[r]),len(L.b),tuple(uw(L)))
    if st.seen.get(r)==v: return
    st.seen[r]=v;w=np.array(uw(L)).reshape(2,st.A,H).transpose(1,2,0);n=len(L.b);b=n*sum(ub('KV'[i//32],q) for i,q in enumerate(uw(L)));ok=(st.n[:,r]==n).all() and (n==0 or (st.w[:,r]==w).all()) and int(st.by[r])==b;ok or J.bad.append(('ledger and packed store differ',r,n,int(st.by[r]),b))
def bind(g):
    names(g);J=g['J'];tally,rel,key,FQ,MG,signs,direct=(g[k] for k in('tally','rel','key','FQ','MG','signs','direct'))
    def oget(li,r,role,a,b): return J.ov.get(role,li,r,a,b)
    def oput(*a): raise RuntimeError('pkv164: decoded values are not stored')
    def hdown(*a): raise RuntimeError('pkv164: this store has a width a KV unit, single blocks cannot go down (pkv163 does that)')
    def sig(r,role):
        def f(I):
            st=J.ov;q={}
            for l,b in zip(I[0].tolist(),I[2].tolist()):
                if (l,b) not in q: q[l,b]=signs(key(r,st.layers[l],role,b),'cpu').reshape(1,D)
            return torch.stack([q[l,b] for l,b in zip(I[0].tolist(),I[2].tolist())]).to(st.dev)
        return f
    def tot(r,role,w,u,v): u,v=u.float(),v.float();q=J.pq.setdefault((J.led[r].j,role,w),torch.zeros(3,device=u.device,dtype=torch.float64));q+=torch.stack([(u-v).square().sum(),(u*v).sum(),u.square().sum()])
    def shd(r,role,b,l,h): return J.sh[r,J.ov.layers[l],role,b][h]
    def hput(r,i,role,b,X,w,chk):
        """blocks b .. of all 4 heads of a layer, from exact values: a prompt, or a row that never goes down"""
        st=J.ov;n=X.shape[1]//128;l=st.li[i];assert w==4;st.ensure(r,role,[(l,h) for h in range(H)],b,n,w);st.put(r,role,(np.full(4*n,l),np.repeat(np.arange(H),n),np.tile(np.arange(b,b+n),H)),w,X.reshape(H*n,128,D));st._sync(r,b,b+n)
        if not(chk or g['CHK']): return
        y=FQ(X,role,w).to(BF)
        if chk: ok=torch.equal(oget(i,r,role,b,b+n),y);tally(f'HK new block {role} at {w} bit: stored = drv3.fq of the exact block',rel(y,X),ok);ok or J.bad.append(('HK new block',r,i,role,b))
        if g['CHK']:
            for q in range(n): assert (r,i,role,b+q) not in J.sh;J.sh[r,i,role,b+q]=y[:,q*128:q*128+128].clone()
    def ulower(s,r,L,chk):
        """what L.ev asks for, on the blocks that are there; units of all layers with the same step together"""
        st=J.ov;C=g['CHK'];q={}
        for role,l,hs,w in L.ev: q.setdefault((-w,role),[]).extend((l,h) for h in hs)
        for (w,role),U in sorted(q.items()):
            w=-w;n=int(st.n[U[0][0],r,U[0][1],RO[role]])
            al=lambda:{(i,o):oget(i,r,o,0,n) for i in st.layers for o in 'KV'}
            old=al() if C and n else None;res=[True,True]
            def seen(I,x,y):
                tot(r,role,w,x,y)
                if chk: res[0]&=torch.equal(st.items(r,role,I,w),y)
                if C:
                    for k,(l,h,b) in enumerate(zip(*(i.tolist() for i in I))): z=J.sh[r,st.layers[l],role,b];res[1]&=torch.equal(x[k],z[h]);z=z.clone();z[h]=y[k];J.sh[r,st.layers[l],role,b]=z;old[st.layers[l],role][h,b*128:b*128+128]=y[k]
            st.lower(r,role,U,w,sig(r,role),g['CVT']=='slope',seen)
            if C and n: new=al();ok=all(torch.equal(old[k],new[k]) for k in old);tally(f'KV unit to {w} bit {role}: every other head, layer, role and block of the row as before, bits',0,ok);ok or J.bad.append(('KV unit, others touched',r,role,w));tally(f'KV unit, stored {role} before a lowering = what was written last',0,res[1]);res[1] or J.bad.append(('KV unit chain',r,role,w))
            if chk and n: tally(f'KV unit to {w} bit {role}: stored = coded values',0,res[0]);res[0] or J.bad.append(('KV unit lowering',r,role,w))
        L.ev=[]
    def uold(s,r,L,k,chk):
        """before the new block k is written: the older blocks go down"""
        if getattr(L,'unit',False) and L.ev: assert k==len(L.b)-1;ulower(s,r,L,chk)
    def unew(s,r,role,b,X,L,chk):
        """= joint164.unew + the lowerings of this step on the new block: exact values > code at the unit's width before this step (signed by way of 3 bit: via3) > down to its width now, in memory; only the last code is stored"""
        st=J.ov;A=st.A;o=32*RO[role];U=torch.stack(X);assert U.shape==(A,H,128,D) and A==8 and not L.ev;x=U.reshape(-1,128,D);I=(np.repeat(np.arange(A),H),np.tile(np.arange(H),A),np.full(A*H,b));d=None;S=None;G={};out=x.clone()
        for i in range(32): a,z=L.wu[o+i],L.u[o+i];G.setdefault((3 if a==2 and L.via3 else a,z),[]).append(i)
        if any(z==2 for _,z in G): d=sig(r,role)(I)
        for (a,z),k in sorted(G.items()):
            J_=tuple(i[k] for i in I);t=st.t(k);st.ensure(r,role,list(zip(J_[0].tolist(),J_[1].tolist())),b,1,z)
            if a==2:
                if S is None: S=enc2(x,role,d,False)      # all 32 at once, as the driver
                p=[None if q is None else q[t] for q in S];y=p[3]
            else:
                y=FQ(x[t],role,a).to(BF);p=None
                for w in range(a-1,z-1,-1):
                    u=y
                    if w==2: p=enc2(u,role,d[t],g['CVT']=='slope');y=p[3]
                    else: v=MG(u,role);p=enc(v,role,w);y=FQ(v,role,w).to(BF)
                    tot(r,role,w,u,y)
                if p is None: p=enc(x[t],role,z)
            st.store(r,role,J_,z,*p[:3],None if z>2 else d[t]);out[t]=y
        st._sync(r,b,b+1)
        if g['CHK']:
            for l,i in enumerate(st.layers): assert (r,i,role,b) not in J.sh;J.sh[r,i,role,b]=out[4*l:4*l+4].clone()
        if chk:
            for l,i in enumerate(st.layers): q=oget(i,r,role,b,b+1);ok=torch.equal(q,out[4*l:4*l+4]) if st.dev=='cpu' or not any(L.u[o+4*l+h]==2 for h in range(H)) else bool(rel(q,out[4*l:4*l+4])<4e-3);tally(f'KV units, new block {role}: stored = its codes at each head\'s width',rel(q,X[l]),ok);ok or J.bad.append(('KV units, new block',r,i,role,b))
    def down(s,r,L,chk):
        """at the prompt's end; after a new block there is nothing left to do"""
        if getattr(L,'unit',False): ulower(s,r,L,chk)
        else: assert not L.ev,'a row that lowers single blocks'
    def attend(qr,Ly,meta,done,lens,sc,nsp_in): import attn164;return attn164.attend(g,qr,Ly,done,lens,sc,nsp_in)
    g.update(oget=oget,oput=oput,hput=hput,hdown=hdown,uold=uold,unew=unew,down=down,attend=attend)
_R=K3.REP
REP=((_R[0][0],_R[0][1]),_R[1],(_R[2][0],_R[2][1].replace('pkv163','pkv164')),_R[3],(_R[4][0],"            if a1>k: uold(s,r,L,k,CHK or r==0)\n"+_R[4][0]),_R[5])
def adapt(s):
    for a,b in REP: assert s.count(a)==1,('pkv164: this text is not joint164.py\'s',s.count(a),a[:90]);s=s.replace(a,b)
    assert 'def unew(' in s and s.count('down(s,r,L,CHK or r==0)')==2,'pkv164 needs a driver with KV units (joint164.py)';return s
on=lambda:os.environ.get('PKV164','1')=='1'
