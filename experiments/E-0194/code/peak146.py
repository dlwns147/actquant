"""peak146.py (step 146): one arm on one FORCED text with what the ledger charges for really held: packed KV tensors made and freed at every lowering, ONE state store, no FP32 slab. Measured, not a ledger.
Arms (meta j): HjS (JS), HjK (JK), HKs (K), SPs (S), PMK (PM-KVQ). Rows, codecs and prompt hooks = joint144.py (text read at run time, hash pinned, not edited). One row (E93_MF=1), eager (--no-graph).
KV   one uint8 tensor a layer, role and block of 128 tokens:  16 bit raw BF16 | 8 / 4 / 3 / 2 bit min / max = engine93hq.qpack's words + its two BF16 ends a group of 128 | signed 2 bit = codes 4 a byte + three FP16 vectors
     (row step, row offset, column scale); the signs are drawn again from the block's key. PM-KVQ's exact first token = one more BF16 row a layer and role, from 8 bit on. The window = the engine's ring (BF16, 256 tokens).
STATE one store under the engine's plan. JS, JK: at the conversion, layer by layer: decode the stored 8-bit codes (sw194.mat), FREE them, make the end plan's tensors, encode once (ls126._write), next layer; the queue tensors stay where they are.
     meta both = 1: all new tensors are made before the first old one is freed (then 'work' of these events contains the whole second state). K, S, PM-KVQ: the engine's plan is HX1017 itself. The layer step = cmp191.step_cmp without its fp32 launch (no row is in mode 0).
READ  measured steps: one block at a time is decoded, running softmax. Other steps (speed only): all blocks decoded once into a dense copy, which is DROPPED before anything is measured.
MEASURED (bytes; reset_peak_memory_stats before each event): each lowering, the coding of a new block, each layer of the conversion, the forward step at every new block, after the conversion, and at the last token.
  stored = KV tensors + window + state codes, scales, queue + write modes: requested bytes, and the allocator's block sizes (memory_snapshot). work = peak - fixed - the smaller of stored before / after: an upper bound of what the event needs beside the stored bytes
  fixed = what stays allocated between events and is not stored: step scratches, GDN convolution state, statistics; listed by name, the rest as 'rest'. base = allocated after the model and the engine are built
ORDER at a new block: conversion, lowering of old blocks, then the new block goes in, already at its last width (values: the accuracy run's chain, new width first, then the lowerings). So stored bytes never pass the ledger's value after the event.
CHECKS a block decodes bit for bit to the accuracy driver's value (FQ / merge3 + FQ / enc / pm0 of the same input), every block, every width; the kernel's own decode of the converted state = torch's; ledger; layout.
OUT.p146.json. usage: peak146.py --spec S --out O --no-graph --stat-from 100000   |   peak146.py cpu146"""
import os,sys,hashlib
def text():
    F=os.path.join(os.path.dirname(os.path.abspath(__file__)),'joint144.py');s=open(F).read();h=hashlib.md5(s.encode()).hexdigest();assert h=='68202a3a69cc5e0870dada0f435dd0f2',('joint144.py has changed',h)
    for a,b in(("CPUT=sys.argv[1:]==['cpu144'];CPS='s144'","CPUT=sys.argv[1:]==['cpu146'];CPS=os.environ.get('P146_SPEC','s146JS')"),("os.environ['E93_MF']='6'","os.environ['E93_MF']='1'")): assert s.count(a)==1,a;s=s.replace(a,b)
    cut=lambda a,b:s[s.index(a):s.index(b,s.index(a))]
    return s[:s.index('# ---------------------------------------------------------------- the two arenas')]+cut('class J:','def ova(')+cut('def pm0(','def pmput(')+cut('def sdpa(','def install(rows)'),F
if __name__!='__main__': raise ImportError('a program, not a module')
HERE=os.path.abspath(__file__);CODE=os.path.dirname(HERE);_t,__file__=text();exec(compile(_t,'peak146(joint144.py)','exec'),globals());__file__=HERE
import gc,time
import gdn126 as G,ls126,state98f as SF
UNIT=int(os.environ.get('P146_UNIT','1'))      # layers coded together in one signed encode: 1 | 8 (as the accuracy run)
BR0=torch.uint8;SW=V2.SW;rnd=lambda n:-(-n//512)*512;nby=lambda t:t.numel()*t.element_size()
# ---------------------------------------------------------------- packed blocks
def buf(ts):
    """tensors -> one uint8 tensor"""
    b=torch.empty(sum(nby(t) for t in ts),dtype=BR0,device=ts[0].device);o=0
    for t in ts: t=t.contiguous().view(BR0).reshape(-1);b[o:o+t.numel()]=t;o+=t.numel()
    return b
def cutb(b,*sh):
    o=0;r=[]
    for t,s in sh: n=int(np.prod(s))*t.itemsize;r.append(b[o:o+n].view(t).view(s));o+=n
    assert o==b.numel(),(o,b.numel());return r
class Blk:
    __slots__=('w','sg','b','role','key')
    def __init__(s,w,sg,b,role,key): s.w,s.sg,s.b,s.role,s.key=w,sg,b,role,key
def kpack(x,role,w):
    """x [H, 128, D] BF16 -> min / max codes at w bits, or raw"""
    if w>=16: return Blk(16,False,buf([x]),role,None)
    return Blk(w,False,buf(Q.qpack((x.transpose(1,2) if role=='K' else x).contiguous(),w)),role,None)
rotr=lambda x,d:((x.float()@EF.HP.hadamard(D,x.device).float())*d)@EF.HP.hadamard(D,x.device).float()      # enc's r
def scode(x,role,slope):
    """kvarn.codec (slope: joint144.slope1f) of [n, 128, D] rotated values, line by line, but -> codes 0 .. 3 and the three FP16 vectors it multiplies with"""
    h,n,_=x.shape;t=x.float().reshape(-1,128,D);t=t.transpose(1,2) if role=='K' else t;b,sc,sr=kvarn.varn(t);lo,hi=b.amin(2,keepdim=True),b.amax(2,keepdim=True);s=((hi-lo)/3).clamp_min(1e-10);q=((b-lo)/s).round().clamp(0,3);f=lambda z:z.half().float()
    if not slope: return q,(sr*s).half(),(sr*lo).half(),sc.half()
    c=f(sc);u=q*(s*sr)+lo*sr;m=u.mean(2,keepdim=True);ct=lambda z:z-z.mean(2,keepdim=True);T_=ct(t);g=lambda z:(ct(z)*T_).sum(2,keepdim=True);a=((g(t)-g(m*c))/g((u-m)*c).clamp_min(1e-10)).clamp(.5,2.);return q,(a*s*sr).half(),(a*lo*sr+(1-a)*m).half(),sc.half()
def spack(X,role,keys,slope):
    """X [units, H, 128, D] -> a block a unit"""
    u=X.shape[0];d=torch.cat([signs(k,X.device) for k in keys]);p=scode(rotr(X,d).reshape(u*H,128,D),role,slope);q=p[0].to(BR0);q=q.view(*q.shape[:2],-1,4);q=q[...,0]|(q[...,1]<<2)|(q[...,2]<<4)|(q[...,3]<<6)
    return [Blk(2,True,buf([z[i*H:i*H+H] for z in(q,*p[1:])]),role,k) for i,k in enumerate(keys)]
def dec(bs):
    """list of blocks of one kind -> [units, H, 128, D] BF16"""
    b=bs[0];K_=b.role=='K';R_,C_=(D,128) if K_ else (128,D)
    if b.w==16: return torch.stack([cutb(x.b,(BF,(H,128,D)))[0] for x in bs])
    if not b.sg:
        y=torch.stack([Q.qunpack(*[z.contiguous() for z in cutb(x.b,(torch.int32,(H,R_,C_*b.w//32)),(BF,(H,R_,C_//128)),(BF,(H,R_,C_//128)))],b.w) for x in bs]);return (y.transpose(2,3) if K_ else y).contiguous().to(BF)
    f16=torch.float16;p=[cutb(x.b,(BR0,(H,R_,C_//4)),(f16,(H,R_,1)),(f16,(H,R_,1)),(f16,(H,1,C_))) for x in bs];c,a,o,s=(torch.cat([z[i] for z in p]) for i in range(4));q=torch.stack([c&3,(c>>2)&3,(c>>4)&3,c>>6],-1).flatten(2).float();y=(q*a.float()+o.float())*s.float()
    y=(y.transpose(1,2) if K_ else y).reshape(len(bs),H,128,D);return rotr(y,torch.cat([signs(x.key,y.device) for x in bs])).to(BF)
def ref(x,role,w,j,keys,new=False,first=False):
    """the accuracy driver's values: x [layers, H, 128, D] BF16, stored (or exact: new) -> at width w"""
    if j=='SPs': return enc(x,role,keys)
    if j=='PMK': return torch.stack([pm0(y,role,w,first).contiguous().to(BF) for y in x])
    if new: return torch.stack([FQ(y,role,w).to(BF) for y in x])
    return enc(x,role,keys,slope1f) if w==2 else torch.stack([FQ(MG(y,role),role,w).to(BF) for y in x])
# ---------------------------------------------------------------- the store
class S146:
    kv={};first={};sh={};z={};att=None;ev=[];bad=[];tl={};L=None;eng=None;sl=None;j=None;M=0;p=0;end=0;meas=False;base=0;fixed={};fx=0;LB=None;kb=None;coB=None;Y=None;prom={};n=0;after=False;both=False;first_step=True;err=None;st={};last=0;grp=None;bt=0;t0=0.
Z=S146
ky=lambda li,role,b:(Z.grp,li,role,b)
cu=torch.cuda.is_available()
def sync(): cu and torch.cuda.synchronize()
def alloc(): return torch.cuda.memory_allocated() if cu else 0
def peak(): return torch.cuda.max_memory_allocated() if cu else 0
def reset(): sync();cu and torch.cuda.reset_peak_memory_stats()
def tally(n,ok,c=1): k=Z.tl.setdefault(n,[0,0]);k[0]+=c;k[1]+=ok
def get(li,role,b):
    x=dec([Z.kv[li,role,b]])[0]
    if b==0 and (li,role) in Z.first: x[:,0]=Z.first[li,role]
    return x
def getu(ro,b,li=None):
    """block b of the layers li, decoded UNIT layers together (last digits of the rotation back may depend on how many go in at once)"""
    li=list(Z.att) if li is None else li;o=[]
    for i in range(0,len(li),UNIT):
        x=dec([Z.kv[q,ro,b] for q in li[i:i+UNIT]])
        for y,q in zip(x,li[i:i+UNIT]):
            if b==0 and (q,ro) in Z.first: y[:,0]=Z.first[q,ro]
        o.append(x)
    return torch.cat(o)
def held():
    """name -> tensors the ledger charges for"""
    S=Z.sl.state['S'];o={'KV':[x.b for x in Z.kv.values()],'first token':list(Z.first.values()),'window':[t for i in Z.att for t in(Z.sl.cache.layers[i].wk,Z.sl.cache.layers[i].wv)],'state codes':[d[n] for d in S.values() for n in('codes','aux') if d[n] is not None],'state queue':[d[n] for d in S.values() for n in SW.QN],'write modes':[S[0]['mode']]};return o
def stor(ts): return list({t.untyped_storage().data_ptr():t.untyped_storage().nbytes() for t in ts}.items())
def sizes(snap=False):
    """-> requested, allocated bytes by name. Allocated: the caching allocator's blocks (snap) or its rounding rule, 512 B"""
    m={}
    if snap and cu: m={b['address']:b['size'] for g in torch.cuda.memory_snapshot() for b in g['blocks'] if 'address' in b and b['state'].startswith('active')}
    r,a={},{}
    for k,ts in held().items():
        q=stor(ts);r[k]=sum(n for _,n in q);a[k]=sum(m.get(p,rnd(n)) for p,n in q)
        if m and any(p not in m for p,_ in q): Z.bad.append(('a stored tensor is no block of the allocator',k))
    return r,a
def stored(): return sum(sizes()[1].values())
def others():
    """allocated between events, not stored, by name"""
    ss=Z.eng.state_store;c=[x for i in Z.eng.rec for x in Z.sl.cache.layers[i].conv_states.values() if torch.is_tensor(x)];o={'step scratches (logical state, its copy, matrix before the write)':[x for x in(getattr(ss,'SSf',None),getattr(ss,'SOf',None),C.BUF.get('Y')) if x is not None],'GDN convolution state':c,'statistics':[t for v in C.CS.values() for t in v[1:]]+[BN.S.st]+[x for x in(getattr(J,'pl',None),) if x is not None]};return {k:sum(rnd(n) for _,n in stor(v)) for k,v in o.items()}
def event(kind,f,**k):
    """run f, note its peak"""
    if not Z.meas: f();return
    a=stored();reset();f();sync();q=peak();b=stored();Z.ev.append(dict(k,n=Z.n,kind=kind,before=a,after=b,peak=q-Z.base,work=q-Z.base-Z.fx-min(a,b)))
def quiet():
    """fixed part, between events, no dense copy"""
    gc.collect();sync();x=alloc()-Z.base-stored();o=others();o['rest']=x-sum(o.values());return x,o
# ---------------------------------------------------------------- KV events
def units(f):
    for i in range(0,8,UNIT): f(slice(i,min(8,i+UNIT)))
def put(b,xs,w,j,chain=()):
    """new block b from exact values xs(role, layers) [.., H, 128, D] at width w (PMK: a list), then through the widths of chain; one tensor a layer and role is made, at the last width"""
    for ro in 'KV':
        def g(c):
            li=Z.att[c];x=xs(ro,c);ws=w[c] if isinstance(w,list) else [w]*len(li);ch=chain[c] if isinstance(chain,list) else [chain]*len(li);ks=[ky(i,ro,b) for i in li]
            if j=='SPs': B=spack(x,ro,ks,False)
            elif j=='PMK':
                B=[]
                for i,y,w0,q in zip(li,x,ws,ch):
                    f0=y[:,0].clone() if b==0 and (q[-1] if q else w0)<16 else None
                    for v in(w0,*q[:-1]) if q else (): y=pm0(y,ro,v,b==0)
                    e=q[-1] if q else w0
                    if f0 is not None: y=y.clone();y[:,0]=y[:,1];Z.first[i,ro]=f0
                    B.append(kpack(y.contiguous(),ro,e))
            else:
                assert len({tuple(q) for q in ch})==1;B=[kpack(y.contiguous(),ro,ws[0]) for y in x]
                for v in ch[0]: B=down(B,ro,v,ks)
            for i,y in zip(li,B): Z.kv[i,ro,b]=y
        units(g)
def down(B,ro,w,ks):
    """blocks of an HK arm from what they store to width w"""
    x=dec(B);return spack(x,ro,ks,True) if w==2 else [kpack(MG(y,ro),ro,w) for y in x]
def lower(b,w):
    for ro in 'KV':
        def g(c):
            li=Z.att[c]
            for i,y in zip(li,down([Z.kv[i,ro,b] for i in li],ro,w,[ky(i,ro,b) for i in li])): Z.kv[i,ro,b]=y      # the old tensor is freed here
        units(g)
def halve(z,w,n):
    i=Z.att[z]
    for ro in 'KV':
        for b in range(n):
            y=get(i,ro,b)
            if b==0: f0=y[:,0].clone();y[:,0]=y[:,1];Z.first[i,ro]=f0
            Z.kv[i,ro,b]=kpack(y,ro,w)
def same(b,want,what,li=None):
    for ro in 'KV':
        for i,y,g in zip(li or Z.att,want[ro],getu(ro,b,li).cpu()):
            ok=torch.equal(g,y);tally(f'{what}, {ro}: packed tensor decodes to the accuracy run\'s value, bit for bit',ok)
            if not ok: x=g.float();Z.bad.append((what,ro,i,b,'values that differ',int((x!=y.float()).sum()),'largest',float((x-y.float()).abs().max())))
def want(b,xs,j,ws,new):
    """reference chain: xs {role: [8, ..]} BF16; ws = widths one after another (PMK: a list a layer)"""
    o={}
    for ro in 'KV':
        ks=[ky(i,ro,b) for i in Z.att]
        if j=='PMK':
            r=[]
            for y,q in zip(xs[ro],ws):
                for v in q: y=ref(y[None],ro,v,j,None,first=b==0)[0]
                r.append(y)
            o[ro]=torch.stack(r).cpu()      # references lie on the CPU: they are not part of what is measured
        else:
            y=xs[ro]
            for q,v in enumerate(ws): y=ref(y,ro,v,j,ks,new=new and q==0)
            o[ro]=y.cpu()
    return o
def window(sl,k,dev): p=torch.arange(128*k,128*k+128,device=dev)%EF.W;return lambda ro,c:torch.stack([getattr(sl.cache.layers[i],'wk' if ro=='K' else 'wv')[0][:,p] for i in Z.att[c]])
allb=lambda b:{ro:getu(ro,b) for ro in 'KV'}
def pack(s,sl):
    """in place of the engine's packing of new blocks: ledger first, then the events in the order of the docstring"""
    if sl.items[0] is None: return
    n=int(sl.lens[0]);Z.n=n;L=Z.L
    if Z.meas: sync();q=peak();b=stored();Z.ev.append(dict(n=n,kind='step',before=b,after=b,peak=q-Z.base,work=q-Z.base-Z.fx-b));Z.after=False
    t,d0=s._target(n),sl.done.get(0,0)
    if t>d0:
        Z.fx,_=quiet()      # the step's logits are alive now
        assert Z.meas and Z.sh=={} and t==d0+128 and len(L.b)==d0//128;n0=len(L.b);x0,w0=L.x,list(L.w);L.add(1,n);j=L.j;dev=s.dev
        if x0 and not L.x: convert(sl)
        if j=='PMK':
            ch=[[] for _ in range(8)]
            for z,w in L.ev:
                wt=[(b,{ro:ref(get(Z.att[z],ro,b)[None],ro,w,j,None,first=b==0).cpu() for ro in 'KV'}) for b in range(n0)] if n0 else [];event(f'layer to {w} bit',lambda:halve(z,w,n0),layer=z,blocks=n0);ch[z].append(w)
                for b,y in wt: same(b,y,f'PM-KVQ halved to {w} bit',[Z.att[z]])
                del wt
            xs=window(sl,n0,dev);y=want(n0,{ro:xs(ro,slice(0,8)) for ro in 'KV'},j,[[a,*q] for a,q in zip(w0,ch)],True);event('new block',lambda:put(n0,xs,w0,j,chain=ch),w=max(L.w));same(n0,y,'PM-KVQ new block');del xs,y
        else:
            ev=L.ev if L.h else []
            for b,w in ev:
                if b==n0: continue
                y=want(b,allb(b),j,[w],False);event(f'block to {w} bit',lambda:lower(b,w),block=b);same(b,y,f'lowered to {w} bit');del y
            ch=[w for b,w in ev if b==n0];wn=2 if j=='SPs' else L.wn;xs=window(sl,n0,dev);y=want(n0,{ro:xs(ro,slice(0,8)) for ro in 'KV'},j,[wn,*ch],True);event('new block',lambda:put(n0,xs,wn,j,chain=tuple(ch)),w=ch[-1] if ch else wn);same(n0,y,f'new block at {ch[-1] if ch else wn} bit');del xs,y
        sl.done[0]=t;fx,o=quiet();r,a=sizes(True);tot=sum(a.values());led=L.now();Z.ev.append(dict(n=n,kind='stored',req=r,alloc=a,ledger=led,widths=[list(L.w),len(L.b)] if j=='PMK' else [L.b.count(w) for w in(4,3,2)],x=L.x,after=tot,reserved=torch.cuda.memory_reserved()-Z.base if cu else 0,fixed=fx,rest=o['rest']))
        if led>Z.M: Z.bad.append(('ledger over the limit',n,led,Z.M))
        if [x.w for x in(Z.kv[Z.att[0],'K',b] for b in range(len(L.b)))]!=([L.w[0]]*len(L.b) if j=='PMK' else L.b): Z.bad.append(('widths held against the ledger',n))
    assert len(Z.kv)==16*(t//128) if t>d0 else True
# ---------------------------------------------------------------- state
def convert(sl):
    """the only store goes from the engine's plan to the end plan, from its own codes, at the phase of the last encode"""
    ss=Z.eng.state_store;S=sl.state['S'];t=int(d170.TT[0])-1;ia=torch.tensor([0],device=ss.dev);sl.views.clear();keep=dict(d170.CUR);E=[];stub=types.SimpleNamespace(lay=Z.LB,dev=ss.dev,base=types.SimpleNamespace(plan=Z.pB,_pd={},group=ss.base.group))
    mk=lambda j:dict(codes=torch.zeros(1,Z.LB[j].NB,dtype=BR0,device=ss.dev),aux=torch.zeros(1,Z.LB[j].NA,dtype=torch.float16,device=ss.dev));N={};q0=[{n:S[j][n].clone().cpu() for n in SW.QN} for j in S]
    if Z.both: event('state: new tensors made, old ones still held',lambda:N.update({j:mk(j) for j in S}))
    for j in sorted(S):
        d=S[j];XR=SW.mat(ss.lay[j],d,0,j,t).cpu()
        def g():
            XA=SW.mat(ss.lay[j],d,0,j,t)
            if not Z.both: d['codes']=d['aux']=None;N[j]=mk(j)
            d170.CUR.update(layer=j,t=t)
            try: ls126._write(stub,{'S':{j:dict(N[j],f32=XA[None])}},[ia])
            finally: d170.CUR.update(keep)
            if not Z.both: d.update(N.pop(j))
        event('state layer to the end plan',g,layer=j)
        if not Z.both: XB=SW.mat(Z.LB[j],d,0,j,t).cpu();E.append(((XB-XR).square().sum((1,2))/XR.square().sum((1,2)).clamp_min(1e-30)).numpy())
    if Z.both:
        for j in sorted(S): XR=SW.mat(ss.lay[j],S[j],0,j,t).cpu();S[j].update(N.pop(j));XB=SW.mat(Z.LB[j],S[j],0,j,t).cpu();E.append(((XB-XR).square().sum((1,2))/XR.square().sum((1,2)).clamp_min(1e-30)).numpy())
    for j in S: ss.lay[j]=Z.LB[j];C.CS[j]=(torch.tensor(Z.coB[j],device=ss.dev).contiguous(),C.CS[j][1].zero_())
    C.KAP,C.TAU=Z.kb;Z.Y=XB;Z.err=np.stack(E);SW.W.bits=Z.bits;x=SW.over(Z.err);tally('conversion: heads within sw194\'s limits of the re-encode error',int((~x).sum()),x.size);Z.after=True
    if x.sum()>.02*x.size: Z.bad.append(('the state is encoded wrongly',int(x.sum())))
    if any(not torch.equal(S[j][n].cpu(),q[n]) for j,q in enumerate(q0) for n in SW.QN): Z.bad.append('the queue changed at the conversion')
    print(f'[p146] state converted at {Z.n} tokens, {"both stores held" if Z.both else "layer by layer"}; relative squared error median {np.median(Z.err):.5f} max {Z.err.max():.5f}',flush=True)
def step_one(GS,s,j,qc,kc,vc,gc_,bc,o,L,d,SS,l2,m,Hh,Hk,DK,DV,MM,NW,NWC,PER):
    """cmp191.step_cmp, line by line, without the fp32 launch"""
    mode=d['mode'];assert SS.shape==(1,32,128,128) and m==1 and (not Z.meas or int(mode[0])==2),(SS.shape,m)
    if 'Y' not in C.BUF: C.BUF['Y']=torch.zeros_like(SS)
    if j not in C.CS: C.CS[j]=(torch.tensor(C.CO[j],device=SS.device).contiguous(),torch.zeros(m,L.H,5,device=SS.device))
    C.K9.m0(L,d,C.BUF['Y'],mode,d170.TT,j,d170.DM)
    GS.step(qc,kc,vc,gc_,bc,o,L,d,SS,L.xcls,l2,m,Hh,Hk,DK,DV,MM,NW=NW,nw=NWC,per=PER,mode=mode.clamp(max=1),msel=1,chk=True,**d170.kw(j,d))
    C.K9.comp(L,d,SS,C.BUF['Y'],kc,gc_,bc,*C.CS[j],mode,d170.TT,C.KAP,C.TAU,j,d170.DM,l2,Hk)
    BN.G9.step(L,d,SS,mode,d170.TT,BN.S.ut[j],BN.S.st[j],BN.LAM,j,d170.DM);d170.after(j)
# ---------------------------------------------------------------- read
def attend(qr,Ly,meta,done,lens,sc,nsp):
    """[1, 16, D] rotated query -> read, fp32; cached blocks from the packed tensors, the last tokens from the ring"""
    i=Ly.li;d=Z.sl.done.get(0,0);n=Z.n_read+1;q=qr[0].view(H,4,D);p=torch.arange(d,n,device=q.device)%EF.W;assert 0<n-d<=EF.W;kw_,vw=Ly.wk[0][:,p].float(),Ly.wv[0][:,p].float()
    if not Z.meas:
        if i not in Z.sh: Z.sh[i]=tuple(torch.cat([get(i,ro,b) for b in range(d//128)],1) if d else kw_[:,:0].to(BF) for ro in 'KV')
        k,v=Z.sh[i];return (torch.softmax(torch.cat([q@k.float().transpose(1,2),q@kw_.transpose(1,2)],-1)*sc,-1)@torch.cat([v.float(),vw],1)).reshape(1,16,D)
    m=torch.full((H,4,1),float('-inf'),device=q.device);l=torch.zeros_like(m);o=torch.zeros(H,4,D,device=q.device)
    for b in range(-1,d//128):
        e=(q@(kw_ if b<0 else get(i,'K',b).float()).transpose(1,2))*sc;x=torch.maximum(m,e.amax(-1,keepdim=True));a=(m-x).exp();u=(e-x).exp();l=l*a+u.sum(-1,keepdim=True);o=o*a+u@(vw if b<0 else get(i,'V',b).float());m=x
    y=(o/l).reshape(1,16,D)
    if Z.cmp:      # against a dense softmax over the same decoded blocks (smoke)
        k,v=(torch.cat([get(i,ro,b).float() for b in range(d//128)]+[w],1) for ro,w in(('K',kw_),('V',vw)));z=(torch.softmax(q@k.transpose(1,2)*sc,-1)@v).reshape(1,16,D);r=float((y-z).norm()/z.norm());Z.rd=max(Z.rd,r);tally('read a block at a time = dense softmax within 1e-3',r<1e-3)
    return y
Z.cmp=os.environ.get('P146_CMP')=='1';Z.rd=0.;Z.n_read=0
class Nul:
    """takes the writes to the FP32 slab that is not there"""
    def __setitem__(s,k,v): pass
# ---------------------------------------------------------------- driver
def install(rows):
    C.install();ls126.step_ls=step_one;x=rows[0];j=Z.j=x['meta']['j'];Z.p=len(x['prompt_ids']);Z.M=x['meta']['M'];Z.end=Z.p+x['n_end'];Z.grp=x['group'];Z.both=bool(x['meta'].get('both'));b0=EI.build;J.rows=rows;a0=P.ArenaLayer.__init__;jt=j in JT;assert len(rows)==1 and x['sched']==[[1,['rsr']]] and len(x['hist'])==x['n_end']==x['t_b'] and j in('SPs','PMK')+HK and '--no-graph' in sys.argv+['--no-graph']*CPUT
    def init(s,eng,li,Tcap): a0(s,eng,li,Tcap);s.ak=torch.zeros(EF.MF,8,dtype=BR0,device=eng.dev);s.av=torch.zeros_like(s.ak)      # the engine's own arena is not used
    def put_all(s,r,role,w,Tc,X):      # join: the prompt's blocks at the width the arm reads it with
        w={'PMK':16,'SPs':2}.get(j,4);n=X.shape[1]//128;X=X.reshape(H,n,128,D).transpose(0,1).contiguous();ks=[ky(s.li,role,b) for b in range(n)];Y=enc(X,role,ks) if j=='SPs' else torch.stack([FQ(y,role,w).to(BF) for y in X]);B=spack(X,role,ks,False) if j=='SPs' else [kpack(y.contiguous(),role,w) for y in X]
        G_=dec(B) if UNIT>1 and n else None
        for b in range(n):
            Z.kv[s.li,role,b]=B[b];g=get(s.li,role,b) if UNIT==1 else G_[b];ok=torch.equal(g,Y[b]);tally(f'prompt block at {w} bit, {role}: packed tensor decodes to the accuracy run\'s value, bit for bit',ok)
            if not ok: Z.bad.append(('prompt block',s.li,role,b,int((g!=Y[b]).sum())))
    def build(*a,**k):
        eng,ctx=b0(*a,**k);Z.eng=eng;Z.att=np.array(eng.att);dev=eng.dev;ss=eng.state_store;f=lambda q:{q_:(torch.as_tensor(np.asarray(b)),torch.as_tensor(np.asarray(w)).float()) for q_,(b,w) in torch.load(q,map_location='cpu',weights_only=False)['plan'].items()};assert (len(eng.att),eng.nkv,eng.hd,EF.MF)==(8,H,D,1) and V2.nbytes(ss.lay)==(XB if jt else PB) and (C.NAME=='U8h')==jt,'plan'
        if jt:
            Z.pB=f(os.environ['E194_PLANB']);Z.LB={q:G.Lay(*Z.pB[q],dev) for q in range(24)};z=np.load(C.coef_path(os.environ['E194_CMPB']));Z.coB=np.stack([z[q] for q in('ah','bh','ch')],-1).astype(np.float32);Z.kb=(float(z['kap']),float(z['tau']));Z.bits=np.array([[ss.lay[q].bits,Z.LB[q].bits] for q in range(24)]);assert V2.nbytes(Z.LB)==PB and str(z['plan']) in('any','HX1017')
        if not CPUT:
            J.ph=torch.tensor(np.asarray(C.Z['ph']),dtype=torch.float32,device=dev) if jt else None;phook(ss.base,None,dev,1)
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as AF;AF['sdpa']=sdpa(AF['sdpa'])
        Z.base=alloc();pf,st=eng.prefill,eng.step
        def prefill(ids,*b,**q):
            assert list(ids)==x['prompt_ids'] and chunk169.CK['w']==3;sl=eng.__dict__.get('_slices',[None])[-1]
            if sl is not None:
                for d in sl.state['S'].values(): d['f32']=Nul()
                eng._slices=[sl];gc.collect();cu and torch.cuda.empty_cache()
            J.cur=0 if j=='SPs' else None;J.pr=0;J.sg=0;chunk169.CK['w']=16 if j=='PMK' else 4 if j in HK else 3;Z.prom=dict(before=alloc()-Z.base);reset()
            try: out=pf(ids,*b,**q)
            finally: J.pr=J.cur=None;chunk169.CK['w']=3
            assert CPUT or J.sg==(16 if j=='SPs' and (len(ids)-1)//128>1 else 0),('codec calls of the prompt',J.sg);sync();Z.prom.update(forward=peak()-Z.base,dense_kv=2*8*H*D*2*len(ids),tokens=len(ids));return out
        def step(sl,toks,m=None):
            n=int(sl.lens[0]);Z.n_read=n;Z.n=n
            if Z.first_step:
                Z.first_step=False;Z.sl=sl;sync();Z.prom['with_join']=peak()-Z.base;L=Z.L=Row(j,sl.done[0]//128,Z.M,Z.p,x['meta'].get('pmk'));ss._ex={};S=sl.state['S'];md=torch.stack([S[q]['mode'][0] for q in range(24)]).view(24,1)
                for q in range(24): S[q]['mode']=md[q];S[q]['f32']=Nul()
                for a in('prefill_pw','pre_codes','_pw_b','_pre_b'):
                    if isinstance(getattr(ss,a,None),dict): setattr(ss,a,{})
                ss.last=None
                if getattr(ss,'pw',None) is not None: ss.pw.layers={}
                sl.views.clear();gc.collect();cu and torch.cuda.empty_cache();Z.t0=time.time();Z.meas=True;Z.fx,Z.fixed=quiet();r,a=sizes(True);Z.ev.append(dict(n=n,kind='stored',req=r,alloc=a,ledger=L.now(),widths=[list(L.w),len(L.b)] if j=='PMK' else [L.b.count(w) for w in(4,3,2)],x=L.x,after=sum(a.values()),fixed=Z.fx,reserved=0))
                if not all(tuple(sl.rows[0][i][0][0][:2])==(3,3) for i in eng.att) or L.now()>Z.M: Z.bad.append('the prompt')
            first=not hasattr(Z,'one');Z.one=1
            Z.meas=eng._target(n+1)>sl.done[0] or n+1>=Z.end-1 or Z.after or n in(Z.p,Z.p+1)
            if Z.meas: Z.sh.clear();Z.fx,Z.fixed=quiet();reset()
            y=Z.Y;Z.Y=None;o=st(sl,toks,m)
            if y is not None: k=int((C.BUF['Y'][0].cpu()!=y).sum());tally('first step after the conversion: the kernel reads the converted codes as torch does (last layer), values',y.numel()-k,y.numel());k and Z.bad.append(('kernel decode of the converted state',k))
            if first: Z.ev=[e for e in Z.ev if e['kind']!='step']      # the first step makes the scratches; the next one is measured
            Z.last=n+1;return o
        eng.prefill,eng.step=prefill,step;return eng,ctx
    P.ArenaLayer.__init__,P.ArenaLayer.put_all,EF.EngineF._pack_rows,EI.attend_arena_i,EI.build=init,put_all,pack,attend,build
def width_table():
    """a block of 128 tokens of all 8 layers at every width: the ledger's bytes, the packed tensors' bytes, the allocator's"""
    o={};dev=Z.eng.dev;X=torch.randn(H,128,D,generator=torch.Generator().manual_seed(0)).to(BF).to(dev)
    for w,sg,f in((16,0,8*PQB[16]),(8,0,8*PQB[8]),(4,0,8*PQB[4]),(3,0,B3),(2,0,8*PQB[2]),(2,1,B2)):
        t=[spack(X[None],ro,[('t',0,ro,0)],False)[0].b if sg else kpack(X,ro,w).b for ro in 'KV'];o[f'{w} bit'+(' signed' if sg else ' min / max' if w<16 else '')]=dict(ledger=f,tensors=8*sum(map(nby,t)),allocated=8*sum(rnd(nby(q)) for q in t))
    return o
def finish(out):
    C.finish(out);r,a=sizes(True);S={'kv':sum(HB(Z.j,w) for w in Z.L.b) if Z.L.h else None,'window':WIN,'state':LS if not Z.L.x else XB};wt=width_table();x=J.rows[0]
    if (Z.L.sx is None)!=(Z.err is None): Z.bad.append('no conversion')
    if Z.last!=Z.end-1: Z.bad.append(('steps',Z.last,Z.end))
    for n,(c,k) in sorted(Z.tl.items()):
        print(f'[p146] {n}: {k} of {c}',flush=True)
        if c!=k and 'limits' not in n: Z.bad.append((n,c-k))
    for e in Z.ev:
        if e['kind']=='stored' and sum(e['req'].values())>e['ledger']+32768: Z.bad.append(('stored bytes over the ledger',e['n'],sum(e['req'].values())-e['ledger']))
    json.dump(dict(rid=x['rid'],group=x['group'],j=Z.j,both=Z.both,M=Z.M,plen=Z.p,end=Z.end,own=x['meta'].get('own'),sx=Z.L.sx,log=Z.L.log,base=Z.base,prompt=Z.prom,fixed=Z.fixed,events=Z.ev,widths=wt,final=dict(req=r,alloc=a,formula=S),checks=Z.tl,read_rel=Z.rd,unit=UNIT,err=None if Z.err is None else [float(np.median(Z.err)),float(Z.err.max())],gpu=torch.cuda.get_device_name() if cu else 'cpu',torch=torch.__version__,bad=[str(b) for b in Z.bad]),open(out+'.p146.json','w'))
    s=[e for e in Z.ev if e['kind']=='stored'];m=max(s,key=lambda e:e['after']);w=max((e for e in Z.ev if 'work' in e),key=lambda e:e['work'])
    print(f"[p146] {Z.j}{' both' if Z.both else ''}: limit {Z.M}; most stored {m['after']} B allocated, {sum(m['req'].values())} requested, ledger {m['ledger']} at {m['n']} tokens; fixed beside it {Z.fx} {Z.fixed}; most working memory {w['work']} B in '{w['kind']}' at {w['n']}; prompt {Z.prom}",flush=True)
    for k,v in wt.items(): print(f'[p146] {k}: {v}',flush=True)
    print('[p146] '+('ALL CHECKS PASS' if not Z.bad else f'FAIL (output written), {len(Z.bad)}: {Z.bad[:6]}'),flush=True);assert not Z.bad
def main():
    out=sys.argv[sys.argv.index('--out')+1];assert SPEC['mode']=='gen' and os.path.basename(os.environ['E168_PLAN'])==SPEC['plan']+'.pt' and C.NAME==SPEC['cmp'] and CVT=='slope' and BN.EI.MF==1,(C.NAME,BN.EI.MF)
    BN.install=lambda:install(SPEC['rows']);BN.main();finish(out)
if CPUT: import cpu146;cpu146.go(sys.modules['__main__'])
else: main()
