"""pkv179k.py (step 179): pkv164.py's packed store (a width per KV unit = K or V of one head of one layer) under the common code and window of win179.py; the BF16 arenas and the engine's 3-bit arena are gone. adapt(text) changes a driver win179.adapt() has made (joint179, joint179p, joint179w ..); nothing existing is edited.
CODE    all widths alike: codes + BF16 max, min a group of 128 (K: 128 tokens of a channel; V: 128 channels of a token). No second scale, no signs a block, no extra page. A block of a unit = w code pages of 4,096 B + 1 side page of 1,024 B = the ledger's bytes, no padding. Words as pkv164.py: K word i of channel d = page[i >> 2], word 4 d + (i & 3); V word i of token t = page[i >> 3], word 8 t + (i & 7)
WINDOW  K: blocks 0 .. n // 128 - 1 from their pages. V: a token's code goes into its block's page at the moment it leaves the 128 newest (leave), so the page is true at every token
        The block V is still leaving (number n // 128 - 1) is READ from the V ring: its coded tokens stand there too, as their decoded values, the others exact. So the kernel has no block that is half code, half exact. Costs no memory (the ring of 256 is there), and the block is charged by the ledger as if whole
        NOT YET SMALLEST: both rings keep the engine's 256 slots = 8,388,608 B a row where the ledger has 4,194,304 (K needs 128 slots, V 129 if the kernel read half blocks)
PM-KVQ  exact first token: 32,768 B a row beside the pages (F), charged by its ledger; in K's block 0 its place repeats token 1 (outside the groups), as win179.code does
ORDER   when a block ends: V token leaves at the old width > old blocks go down > the new K block passes through its widths in memory, only the last code is stored > V's pages for it at the last width. Never more bytes than the ledger. The values are those of win179.py, which lowers last: lowering a block or a token needs nothing but itself
API     st = Store(layers, rows, blocks, (code, side pages), dev, first)   get / lower / reset / audit / report as pkv164.py
ENV     PKV179_CHUNK unit-blocks a piece of a lowering (64)"""
import os,numpy as np,torch
import win179 as W9
from pkv163 import H,D,BF,I32,I16,Full,Clear,nopack
CP,SP=4096,1024;RO={'K':0,'V':1};CH=lambda:int(os.environ.get('PKV179_CHUNK','64'));G={}
Q=lambda:G['Q']
# ---------------------------------------------------------------- codes of items [m, 128, D], one item = one unit's block
def cut(c,role): m,k=len(c),4 if role=='K' else 8;w=c.shape[-1]//k;return c.reshape(m,-1,w,k).permute(0,2,1,3).reshape(m,w,1024)
def enc(x,role,w):
    m=len(x);c,mx,mn=Q().qpack((x.transpose(1,2) if role=='K' else x).contiguous(),w);return cut(c,role),torch.cat([mx.reshape(m,256),mn.reshape(m,256)],1).contiguous().view(I16)
def dec(c,side,role,w):
    m=len(c);k=4 if role=='K' else 8;R=D if role=='K' else 128;c=c.reshape(m,w,R,k).permute(0,2,1,3).reshape(m,R,w*k).contiguous();s=side.contiguous().view(BF).reshape(m,2,R,-1);y=Q().qunpack(c,s[:,0].contiguous(),s[:,1].contiguous(),w);return y.transpose(1,2) if role=='K' else y
def mid(x,role,w):
    """win179.lowered up to its last coding: values of w + 1 bit -> middle of two neighbouring levels, BF16"""
    L=2**(w+1)-1;t=(x.transpose(1,2) if role=='K' else x).float();q=t.reshape(*t.shape[:-1],-1,128);lo,hi=q.amin(-1,keepdim=True),q.amax(-1,keepdim=True);u=((hi-lo)/L).clamp_min(1e-10);y=((((q-lo)/u).round().clamp(0,L).div(2,rounding_mode='floor')*2+.5)*u+lo).reshape(t.shape);return (y.transpose(1,2) if role=='K' else y).to(BF)
class Store:
    def __init__(s,layers,rows,blocks,cap,dev,first=False):
        s.layers=list(layers);s.li={i:a for a,i in enumerate(s.layers)};A=s.A=len(s.layers);s.rows,s.NB,s.cap,s.dev=rows,blocks,tuple(map(int,cap)),dev;c,d=(max(1,v) for v in s.cap);z=lambda *n,t=I32:torch.zeros(*n,dtype=t,device=dev)
        s.C=z(c,1024);s.S=z(d,512,t=I16);s.tab=z(A,rows,H,blocks,12);s.wt=z(A,rows,H,2);s.F=z(A,rows if first else 1,2,H,D,t=BF);s.pm=z(rows);s.first=first      # entry: 4 code pages, side page, 0 of K, then of V
        s.h=np.zeros((A,rows,H,blocks,12),np.int32);s.w=np.zeros((A,rows,H,2),np.int32);s.n=np.zeros((A,rows,H,2),np.int32);s.p=np.zeros(rows,bool);s.free=[np.arange(v,dtype=np.int32)[::-1].copy() for v in s.cap];s.nf=list(s.cap);s.low=list(s.cap);s.by=np.zeros(rows,np.int64);s.ver=np.zeros(rows,np.int64);s.seen={};s.lay={}      # lay: the engine's layers, for the V ring
    def __iter__(s): return iter(s.layers)
    def __len__(s): return len(s.layers)
    def values(s): return [Clear(s)]      # refill162c.renew: a[0][r] = 0
    def ring(s,i): return s.lay[i].wv
    def t(s,x): return torch.as_tensor(np.ascontiguousarray(x),dtype=torch.long).to(s.dev)
    def _take(s,k,n):
        if s.nf[k]<n: raise Full(f'packed KV store full: {("code","side")[k]} pages {s.cap}, free {s.nf}, wanted {n}')
        s.nf[k]-=n;s.low[k]=min(s.low[k],s.nf[k]);return s.free[k][s.nf[k]:s.nf[k]+n].copy()
    def _give(s,k,p): p=np.asarray(p).reshape(-1);s.free[k][s.nf[k]:s.nf[k]+len(p)]=p;s.nf[k]+=len(p)
    def _sync(s,r,a,b): s.tab[:,r,:,a:b].copy_(torch.from_numpy(s.h[:,r,:,a:b].copy()));s.wt[:,r].copy_(torch.from_numpy(s.w[:,r].copy()));s.ver[r]+=1
    def _count(s,r): w,n=s.w[:,r].astype(np.int64),s.n[:,r].astype(np.int64);s.by[r]=int((n*(w*CP+SP)).sum())
    def ensure(s,r,role,a,h,b,n,w):
        """blocks b .. b + n - 1 of units (a[i], h[i]) at width w, right behind what they hold"""
        o=RO[role];W,c,m=s.w[a,r,h,o],s.n[a,r,h,o],len(a);assert w in(2,3,4) and b+n<=s.NB and ((c==b)&((W==w)|(c==0))).all(),('one width a unit, no gaps',r,role,b,n,w,s.NB,W.tolist(),c.tolist())
        if s.nf[1]<m*n: s._take(1,m*n)      # raises before anything is taken
        e=np.zeros((m,n,6),np.int32);e[...,:w]=s._take(0,m*n*w).reshape(m,n,w);e[...,4]=s._take(1,m*n).reshape(m,n);s.h[a[:,None],r,h[:,None],np.arange(b,b+n)[None],6*o:6*o+6]=e;s.w[a,r,h,o]=w;s.n[a,r,h,o]=b+n;s._count(r)
    def reset(s,r):
        for o in(0,1):
            for a in range(s.A):
                for h in range(H):
                    n,w=s.n[a,r,h,o],s.w[a,r,h,o]
                    if n: e=s.h[a,r,h,:n,6*o:6*o+6];s._give(0,e[:,:w]);s._give(1,e[:,4])
        s.h[:,r]=0;s.w[:,r]=0;s.n[:,r]=0;s._count(r);s._sync(r,0,s.NB);s.setpm(r,False)
    def setpm(s,r,v): assert s.first or not v;s.p[r]=v;s.pm[r]=int(v)
    # -- values; I = (layer places, heads, blocks), one entry an item
    def pg(s,r,role,I,w): return s.t(s.h[I[0],r,I[1],I[2],6*RO[role]:6*RO[role]+6][:,[*range(w),4]])
    def items(s,r,role,I,w): p=s.pg(r,role,I,w);return dec(s.C[p[:,:w]],s.S[p[:,w]],role,w)
    def store(s,r,role,I,w,c,side): p=s.pg(r,role,I,w);s.C[p[:,:w]]=c;s.S[p[:,w]]=side
    def lower(s,r,role,a,h,w,seen=None):
        """units (a[i], h[i]), all at w + 1, to w bit: every page they hold. seen(I, before, after)"""
        o=RO[role];n=int(s.n[a[0],r,h[0],o]);assert w in(2,3) and (s.n[a,r,h,o]==n).all() and (not n or (s.w[a,r,h,o]==w+1).all()),('not lower',r,role,w)
        if not n: return
        m=len(a);A=(np.repeat(a,n),np.repeat(h,n),np.tile(np.arange(n),m))
        for z in range(0,m*n,CH()):
            I=tuple(i[z:z+CH()] for i in A);x=s.items(r,role,I,w+1);p=enc(mid(x,role,w),role,w);s.store(r,role,I,w,*p);seen and seen(I,x,dec(*p,role,w))
        s._give(0,s.h[A[0],r,A[1],A[2],6*o+w]);s.h[A[0],r,A[1],A[2],6*o+w]=0;s.w[a,r,h,o]=w;s._count(r);s._sync(r,0,n)
    def token(s,R,T,W,X):
        """one V token a row: R rows, T token numbers, W [A, rows, H] widths (numpy), X [A, rows, H, D] exact -> codes into the pages; returns their values"""
        Y=torch.empty_like(X);C,S=s.C.view(-1),s.S.view(-1);e8=torch.arange(8,device=s.dev)
        for w in np.unique(W):
            a,k,h=np.nonzero(W==w);r,t=R[k],T[k];b,j=t//128,t%128;assert (s.w[a,r,h,1]==w).all() and (b<s.n[a,r,h,1]).all();e=s.h[a,r,h,b,6:12].astype(np.int64);z=s.t(np.concatenate([np.stack([a,k,h],1),e[:,:w]*1024+8*j[:,None],e[:,4:5]*512+2*j[:,None]],1));i=(z[:,0],z[:,1],z[:,2]);c,mx,mn=Q().qpack(X[i].contiguous(),int(w))
            C[z[:,3:3+w,None]+e8]=c.reshape(len(a),w,8);S[z[:,3+w:]+torch.tensor([0,1,256,257],device=s.dev)]=torch.cat([mx,mn],1).contiguous().view(I16);Y[i]=Q().qunpack(c,mx,mn,int(w))
        return Y
    def pages(s,role,i,r,a,b):
        """-> BF16 [H, blocks, 128, D] from the pages; a block that is not there = 0; exact first token in its place"""
        o=torch.zeros(H,max(0,b-a),128,D,dtype=BF,device=s.dev);l=s.li[i];q=RO[role]
        for h in range(H):
            n=min(b,int(s.n[l,r,h,q]))-a
            if n>0: o[h,:n]=s.items(r,role,(np.full(n,l),np.full(n,h),np.arange(a,a+n)),int(s.w[l,r,h,q]))
        if s.p[r] and a==0 and b>0 and s.n[l,r,0,q]: o[:,0,0]=s.F[l,r,q]
        return o
    def get(s,role,i,r,a,b):
        """what a reader sees: pages, V's newest block from the ring"""
        o=s.pages(role,i,r,a,b);k=int(s.n[s.li[i],r,0,1])-1
        if role=='V' and a<=k<b: o[:,k-a]=s.ring(i)[r][:,(128*k)%256:(128*k)%256+128]
        return o.flatten(1,2)
    # -- bytes
    def held(s): return dict(pools=s.cap[0]*CP+s.cap[1]*SP,used=int(s.by.sum()),table=(s.tab.numel()+s.wt.numel())*4,first=s.F.numel()*2)
    def audit(s):
        """every page belongs to one block or is free; bytes counted anew; table on the device = the host's"""
        u=[[],[]]
        for o in(0,1):
            for a,r,h in np.argwhere(s.n[...,o]>0): w,n=s.w[a,r,h,o],s.n[a,r,h,o];e=s.h[a,r,h,:n,6*o:6*o+6];u[0].append(e[:,:w].reshape(-1));u[1].append(e[:,4]);assert not e[:,w:4].any() and not s.h[a,r,h,n:,6*o:6*o+6].any()
        u=[np.concatenate(v) if v else np.zeros(0,np.int32) for v in u];assert all(np.array_equal(np.sort(np.concatenate([v,f[:k]])),np.arange(c)) for v,f,k,c in zip(u,s.free,s.nf,s.cap)),'pages lost or used twice';assert int(s.by.sum())==len(u[0])*CP+len(u[1])*SP and np.array_equal(s.tab.cpu().numpy(),s.h) and np.array_equal(s.wt.cpu().numpy(),s.w) and np.array_equal(s.pm.cpu().numpy()>0,s.p)
    def report(s):
        h=s.held();m=2**20;print(f'[pkv179k] pools {h["pools"]/m:.1f} MiB for {s.rows} rows ({h["pools"]/s.rows/m:.2f} a row), least free pages (code, side) {s.low} of {list(s.cap)}; held now {h["used"]/m:.1f} MiB; beside it table {h["table"]/m:.2f}, exact first tokens {h["first"]/m:.2f} MiB; BF16 arenas would be {s.rows*s.NB*128*32768/m:.0f} MiB',flush=True);return h
# ---------------------------------------------------------------- how many pages
def widths(L): return np.array(L.u if L.j=='Tab' else np.tile(np.repeat(L.w,H),2) if L.j=='PMK' else [L.kvw]*64)      # [64]: 32 (V) + 4 layer + head
def needs(L,p,end):
    """L = a fresh ledger row; most (code, side) pages it holds up to end cached tokens, or to the end of its memory"""
    f=lambda:len(L.b)*np.array([int(widths(L).sum()),64]);m=f()
    if L.j=='Tab' and p in L.tab: L.act(p);m=np.maximum(m,f())
    for n in range(128*(p//128+1),end+1,128):
        try: L.add(1,n)
        except AssertionError:
            if L.j!='PMK': raise      # as win179.full
            break
        if L.now()>L.M: break
        m=np.maximum(m,f())
    return m
def capacity(ns,slots): return tuple(int(v) for v in np.sort(np.array(ns),0)[::-1][:slots].sum(0))
# ---------------------------------------------------------------- into the driver
def names(g): G.clear();G.update(Q=g['Q'],EF=g['EF'],g=g)
def slim(P):
    i0=P.ArenaLayer.__init__
    if getattr(i0,'p179k',0): return
    def init(s,eng,li,Tcap): i0(s,eng,li,128);s.Tcap=Tcap      # the engine's 3-bit arena: never read
    init.p179k=1;P.ArenaLayer.__init__=init
def make(g,eng,rows):
    """where the BF16 arenas were made"""
    names(g);J=g['J'];MF=g['EF'].MF;X=g['RF'].rows if 'RF' in g else rows;R=g['Row']
    def need(x): m=x['meta'];p=len(x['prompt_ids']);return needs(g['TAB'](p//128,m['M'],p,m['tab']) if m['j']=='Tab' else R(m['j'],p//128,m['M'],p,m.get('pmk'),m.get('kvw',2)),p,p+x['n_end'])
    st=Store(eng.att,MF,J.T2//128,capacity([need(x) for x in X],MF),eng.dev,any(x['meta']['j']=='PMK' for x in X));slim(g['P']);f0=J.f0;h=st.held();J.f0=lambda q,Ly,meta,done,*a:f0(q,Ly,meta,torch.where(J.a2[:len(done)]>0,0,done),*a)
    print(f'[pkv179k] packed KV store: {MF} slots x {J.T2} tokens, pages {st.cap} = {h["pools"]/2**30:.3f} GiB (the most the {MF} hungriest rows can hold together) in place of {MF*32768*J.T2/2**30:.1f} GiB BF16',flush=True);return st
def bind(g):
    names(g);J=g['J']
    def oget(li,r,role,a,b): return J.ov.get(role,li,r,a,b)
    def no(*a): raise RuntimeError('pkv179k: decoded values are not stored')
    def attend(qr,Ly,meta,done,lens,sc,nsp_in): import attn179k;return attn179k.attend(g,qr,Ly,done,lens,sc,nsp_in)
    def down(s,r,L,chk):
        """the prompt's end; after a new block L.ev is empty"""
        ev,L.ev=L.ev,[];lowers(s,r,L,[(ro,l,h,w) for ro,l,hs,w in ev for h in hs],chk)
    g.update(oget=oget,oput=no,down=down,halve=no,attend=attend)
def sums(J,L,ro,w,x,y): x,y=x.float(),y.float();J.pq.setdefault((ro,w) if L.j=='PMK' else (L.j,ro,w),torch.zeros(3,device=x.device,dtype=torch.float64)).add_(torch.stack([(x-y).square().sum(),(x*y).sum(),x.square().sum()]))      # the driver's record of what lowering costs
def ring(r,b): return r,slice(None),slice((128*b)%256,(128*b)%256+128)
def lowers(s,r,L,ev,chk):
    """ev: [(role, layer place, head, width)], every unit one width at a time"""
    J=G['g']['J'];st=J.ov;q={};[q.setdefault((-w,ro),[]).append((l,h)) for ro,l,h,w in ev]
    for (w,ro),U in sorted(q.items()):
        w=-w;a,h=np.array(U).T;n=int(st.n[a[0],r,h[0],RO[ro]])
        if not n: continue
        m=128*n if ro=='K' else W9.nv(L.nc);al=lambda:{(i,o):st.pages(o,i,r,0,n) for i in st.layers for o in 'KV'};old=al() if chk else None
        def seen(I,x,y):
            c=128*st.t(I[2])[:,None]+torch.arange(128,device=st.dev);k=((c>0)&(c<m))[...,None];sums(J,L,ro,w,x*k,y*k)
            if chk:
                for z,(l,e,b) in enumerate(zip(*(i.tolist() for i in I))): old[st.layers[l],ro][e,b]=y[z];
        st.lower(r,ro,a,h,w,seen)
        b,k=divmod(m,128)
        if ro=='V' and k:      # the prompt's end only: tokens of the block V is leaving, their values in the ring
            for l in sorted(set(a.tolist())): e=[y for x,y in U if x==l];z=st.pages('V',st.layers[l],r,b,b+1)[:,0];f=int(st.p[r] and b==0);v=st.ring(st.layers[l])[r];v[e,(128*b)%256+f:(128*b)%256+k]=z[e,f:k]
        if chk:
            if st.p[r]:
                for (i,o),x in old.items(): x[:,0,0]=st.F[st.li[i],r,RO[o]]
            new=al();ok=all(torch.equal(old[x],new[x]) for x in old);G['g']['tally'](f'pkv179k {ro} to {w} bit: pages = coded values, every other unit of the row untouched',0,ok);ok or J.bad.append(('pkv179k lowering',r,ro,w,U))
def join(Ly,i,r,role,X,p,j,chk):
    """win179.join: a prompt's tokens 0 .. 128 (p // 128) - 1"""
    g=G['g'];J=g['J'];st=J.ov;q=p//128;assert X.shape[1]==128*q;w=W9.w0(J.rows[r]);d=W9.nv(p);l=st.li[i];st.lay[i]=Ly;pm=j=='PMK';u=np.arange(H);x=X.clone()
    if role=='V': x[:,d:]=0
    if pm: st.setpm(r,True);st.F[l,r,RO[role]]=X[:,0];x[:,0]=0 if role=='V' else X[:,1]
    st.ensure(r,role,np.full(H,l),u,0,q,w);I=(np.full(H*q,l),np.repeat(u,q),np.tile(np.arange(q),H));x=x.reshape(H*q,128,D)
    for a in range(0,H*q,CH()): z=slice(a,a+CH());st.store(r,role,tuple(k[z] for k in I),w,*enc(x[z],role,w))
    st._sync(r,0,q)
    if role=='V': b=q-1;k=max(0,d-128*b);y=X[:,128*b:].clone();f=int(pm and b==0);y[:,f:k]=st.pages('V',i,r,b,q)[:,0,f:k];Ly.wv[ring(r,b)]=y
    if g['CHK']:
        a,b=W9.WR()
        if r<a and l in b: W9.S.ex[r,i,role]=X.clone()
    if chk: a=torch.cat([st.pages(role,i,r,0,q-1).flatten(1,2),Ly.wv[ring(r,q-1)]],1) if role=='V' else st.get(role,i,r,0,q);Y=X.clone();d=128*q if role=='K' else d;Y[:,:d]=W9.code(X[:,:d],role,w,pm);ok=torch.equal(a,Y);g['tally'](f'pkv179k prompt {role}: what a reader sees = win179.code, exact tail kept',0,ok);ok or J.bad.append(('pkv179k prompt',r,i,role))
def leave(s,sl):
    """win179.leave: the V token that has just become the 129th newest; code to its page, value to the ring"""
    J=G['g']['J'];st=J.ov;q=[];W9.S.lay=st.lay=sl.cache.layers
    for r,L in J.led.items():
        if sl.items[r] is None: continue
        n=L.nc=int(sl.lens[r]);n>128 and not(L.j=='PMK' and n==129) and q.append((r,n-129))
    if not q: return
    R,T=np.array(q).T;A=[st.ring(i) for i in s.att];z=st.t(np.stack([R,T%256]));X=torch.stack([a[z[0],:,z[1]] for a in A]);Y=st.token(R,T,st.w[:,R][...,1],X)
    for a,y in zip(A,Y): a[z[0],:,z[1]]=y
    W9.S.moved+=len(q)
def new(s,sl,r,k,a1,p,L,chk):
    """win179.new + this token's lowerings, see ORDER"""
    J=G['g']['J'];st=J.ov;assert a1==k+1 and L.nc==128*a1,(r,k,a1,L.nc)
    ev,L.ev=L.ev,[];lowers(s,r,L,[(ro,l,h,w) for ro,l,hs,w in ev for h in hs] if L.j=='Tab' else [(ro,z,h,w) for z,w in ev for ro in 'KV' for h in range(H)],chk)
    x=torch.stack([sl.cache.layers[i].wk[r][:,p] for i in s.att]);a,h=np.divmod(np.arange(32),H);W0=np.array(L.wu if L.j=='Tab' else np.repeat(L.w0,H) if L.j=='PMK' else [L.kvw]*32)[:32];W1=widths(L)
    if L.j=='PMK' and k==0: st.setpm(r,True);st.F[:,r,0]=x[:,:,0];st.F[:,r,1]=torch.stack([sl.cache.layers[i].wv[r][:,0] for i in s.att]);x[:,:,0]=x[:,:,1]
    x=x.reshape(32,128,D);out=x.clone()
    for w0,w1 in sorted({*zip(W0.tolist(),W1[:32].tolist())}):
        z=np.nonzero((W0==w0)&(W1[:32]==w1))[0];t=st.t(z);c=enc(x[t],'K',w0)
        for w in range(w0-1,w1-1,-1): v=dec(*c,'K',w+1);c=enc(mid(v,'K',w),'K',w);sums(J,L,'K',w,v[:,int(k==0):],dec(*c,'K',w)[:,int(k==0):])
        st.ensure(r,'K',a[z],h[z],k,1,w1);st.store(r,'K',(a[z],h[z],np.full(len(z),k)),w1,*c)
        if chk: out[t]=dec(*c,'K',w1)
    for w in np.unique(W1[32:]): z=np.nonzero(W1[32:]==w)[0];st.ensure(r,'V',a[z],h[z],k,1,int(w))
    st._sync(r,k,k+1)
    if chk: y=torch.stack([st.pages('K',i,r,k,k+1)[:,0] for i in s.att]).reshape(32,128,D);f=int(L.j=='PMK' and k==0);ok=torch.equal(y[:,f:],out[:,f:]);G['g']['tally']('pkv179k new K block: pages = its codes',0,ok);ok or J.bad.append(('pkv179k new block',r,k))
def same(J,r,L):
    """ledger = store, bytes and widths"""
    st=J.ov;W=widths(L);v=(int(st.ver[r]),len(L.b),W.tobytes())
    if st.seen.get(r)==v: return
    st.seen[r]=v;n=len(L.b);b=n*int((W*CP+SP).sum());ok=(st.n[:,r]==n).all() and (n==0 or (st.w[:,r].transpose(2,0,1).reshape(-1)==W).all()) and int(st.by[r])==b and b==L.now()-W9.sb(L)-W9.WIN-(32768 if L.j=='PMK' else 0);ok or J.bad.append(('ledger and packed store differ',r,n,int(st.by[r]),b))
def finish(out):
    g=G['g'];c=g['CPUT'];g['CPUT']=True
    try: W9.finish(out)
    finally: g['CPUT']=c
    J=g['J'];st=J.ov;MF=g['EF'].MF
    if c: st.audit();return
    import joint163m;joint163m.end(out,J);u=2**30;m=sorted((int(l.mx) for l in J.led.values()),reverse=True)[:MF];lay=W9.S.lay;a=sum(x.numel()*x.element_size() for i in W9.S.eng.att for x in(lay[i].ak,lay[i].av));h=st.held()
    print(f'[pkv179k] memory: torch peak from the decode slice on {torch.cuda.max_memory_allocated()/u:.2f} GiB (weights in it) | ledger: largest row {m[0]} B, the {len(m)} largest rows together {sum(m)/u:.2f} GiB | allocated: KV pages {h["pools"]/u:.2f} GiB, two rings of 256 {MF*2*W9.WIN/u:.2f} (ledger {MF*W9.WIN/u:.2f}), tables {h["table"]/u:.3f}, engine arena left {a/u:.3f}',flush=True)
REP=(("J.ov={i:tuple(torch.zeros(EF.MF,H*D*J.T2*2,dtype=torch.uint8,device=dev) for _ in 'KV') for i in eng.att};J.a2=torch.zeros(EF.MF,dtype=torch.long,device=dev)","J.a2=torch.zeros(EF.MF,dtype=torch.long,device=dev);J.ov=PK.make(globals(),eng,rows)"),
    ("print(f'[j107] second arena: BF16, {J.T2} tokens a row, {EF.MF*16*2*H*D*J.T2/2**30:.1f} GiB (true bytes are in the ledger)',flush=True);",""),("W9.bind(globals())\n","W9.bind(globals());import pkv179k as PK;PK.bind(globals())\n"),("        P0(s,sl)\n","        PK.nopack(s,sl)\n"),("W9.leave(s,sl)","PK.leave(s,sl)"),("W9.new(s,sl,","PK.new(s,sl,"),("W9.join(s.li,","PK.join(s,s.li,"),("    W9.finish(out)\n","    PK.finish(out)\n"),("n=int(sl.lens[r]);b=L.now();","n=int(sl.lens[r]);b=L.now();PK.same(J,r,L);"))
def adapt(s):
    for a,b in REP: assert s.count(a)==1,('pkv179k: not a driver of win179.adapt()',s.count(a),a[:90]);s=s.replace(a,b)
    return s
