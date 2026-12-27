"""state158.py (step 158): the two state stores of two139u.py with the store chosen PER HEAD. Imported by joint158.py only.
Both stores and both plans' launches exist already (sw194.py: 2 x 4 launches a layer, a program whose gate is off loops 0 times). Here the gate is int32 [rows, heads] instead of [rows] (kern158.py), so a layer may hold some heads in store 1 and the others in store 2 at once:
no store, launch or scratch is added (one bool and two int32 a head and row); the shared scratches (T / X' and M0) are indexed by row x head, a head is live in exactly one store, so nothing is written twice.
  X.hb[layer][row, head]   True = the head lives in store 2. Gates of a step, made inside the captured graph from tensors that change in place: store 1 = row mode of store 1 where not hb, else -1; store 2 = row mode of store 2 where hb, else -1
  row modes                store 1: 2 while any head of the layer is in it, -1 after the last one left; store 2: 2 once any head is in it (so a row wholly in one store has the modes two139u.py gives it)
  convert                  = sw194.to_b for a list of heads: the matrix decoded from the head's stored 8-bit codes at phase TT - 1, one encode by ls126._write at the same phase with plan 2's width and weights, FP8 queue copied byte for byte. The encode is run on the whole layer and only the asked heads' bytes are
                           taken, so a head's codes are those of the whole-row conversion of the same stored values by construction; fits are per head (checked with the other heads set to 0 when chk)
  law                      cmp191 / two139u constants of the store the head is in: a head carries its forgetting and write strength with it
CHECKS (J.bad on failure): bytes of store 2 at a conversion = before, but for the asked heads; store 1 untouched; the kernel's decode of the last layer in the next step = the torch decode of whichever store each head is in; writes counted BY THE KERNELS per row, layer and head in both stores = the table
OUT.s158.npz: ct [row, layer, head] cached tokens at the conversion (-1 never, the prompt's length where store 2 has it from the start), err = relative squared error of that encode, bits [layer, store, head], hcrc [row, blocks, layer, head] (J157_CRC=1): crc32 of the head's codes, scales and queue in its own store after the step that completed the block"""
import zlib,numpy as np,torch
import two139u as V2,kern158 as K
R=V2.R;SW,W,C,BN,BR,d170=V2.SW,V2.W,V2.C,V2.BN,V2.BR,V2.d170;QN=('qp','qps','qv','qvs');u8=torch.uint8
class X: hb=None;ga=[];gb=[];dA={};ct=None;err=None;crc=None;eng=None;n0=0
raw=lambda t:t.contiguous().view(u8)
def cost(L):
    """bytes a head is charged = what is allocated for it: codes, FP16 scales, 8 FP8 queue entries (K and V: 128 codes + an FP32 scale each)"""
    return [nb+2*na+8*264 for _,_,_,nb,na in L.heads]
def gates(q,d):
    hb=X.hb[q];X.ga[q].copy_(d['mode'][:,None]).masked_fill_(hb,-1);X.gb[q].copy_(W.d[q]['mode'][:,None]).masked_fill_(~hb,-1);return X.ga[q],X.gb[q]
def step158(GS,s,j,qc,kc,vc,gc,bc,o,L,d,SS,l2,m,Hh,Hk,DK,DV,MM,NW,NWC,PER):
    """sw194.step_sw with the gates of the heads"""
    B,b=W.L[j],W.d[j];assert m==d['mode'].shape[0] and Hh==L.H and not C.KEEP_T and getattr(GS,'_sts',K._sts) is K._sts
    if 'Y' not in C.BUF: C.BUF['Y']=torch.zeros_like(SS)
    if j not in X.dA: X.dA[j]=dict(d,mode=X.ga[j])      # one dict a layer for good: ls126.lay32 caches by its id
    D=X.dA[j];assert D['codes'] is d['codes'] and D['f32'] is d['f32'];ga,gb=gates(j,d)
    SW.K9.m0(B,b,C.BUF['Y'],gb,d170.TT,j,d170.DM)
    GS.step(qc,kc,vc,gc,bc,o,B,b,SS,B.xcls,l2,m,Hh,Hk,DK,DV,MM,NW=NW,nw=NWC,per=PER,mode=gb.clamp(max=1),msel=1,chk=True,**d170.kw(j,b))
    SW.K9.comp(B,b,SS,C.BUF['Y'],kc,gc,bc,W.co[j],W.cs[j],gb,d170.TT,W.kap,W.tau,j,d170.DM,l2,Hk)
    SW.G9.step(B,b,SS,gb,d170.TT,BN.S.ut[j],W.st[j],BN.LAM,j,d170.DM)
    if j==len(W.L)-1: W.cnt.add_((b['mode']>=2).int())
    C.step_cmp(GS,s,j,qc,kc,vc,gc,bc,o,L,D,SS,l2,m,Hh,Hk,DK,DV,MM,NW,NWC,PER)
def alloc(ss,n):
    nl=len(W.L);H=W.L[0].H;dev=ss.dev;z=lambda t,v=0:[torch.full((n,H),v,dtype=t,device=dev) for _ in range(nl)];X.hb,X.ga,X.gb=z(torch.bool),z(torch.int32,-1),z(torch.int32,-1);X.dA={};X.ct=np.full((n,nl,H),-1,np.int64);X.err=np.full((n,nl,H),np.nan);X.crc=None
def install(n):
    """after two139u.install0"""
    K.install();R.ls126.step_ls=step158;b0=BN.EI.build;own0=V2.own
    def build(*a,**k): eng,ctx=b0(*a,**k);X.eng=eng;alloc(eng.state_store,n);return eng,ctx
    def own(stA,r,sl):
        own0(stA,r,sl);X.ct[r]=int(sl.lens[r])
        for h in X.hb: h[r]=True
    BN.EI.build=build;V2.own=own
def idx(L,hs,dev): return tuple(torch.cat([torch.arange(L.heads[h][i],L.heads[h][i]+L.heads[h][i+2],device=dev) for h in hs]) for i in(1,2))
def encode(ss,XA,j,t):
    """whole layer, one row -> codes, scales in plan 2 (= sw194.to_b's call)"""
    B=W.L[j];d=dict(codes=torch.zeros(1,B.NB,dtype=u8,device=ss.dev),aux=torch.zeros(1,B.NA,dtype=torch.float16,device=ss.dev),f32=XA[None].clone());keep=dict(d170.CUR);d170.CUR.update(layer=j,t=t)
    try: R.ls126._write(W.stub,{'S':{j:d}},[torch.tensor([0],device=ss.dev)])
    finally: d170.CUR.update(keep)
    return d['codes'][0],d['aux'][0]
@torch.no_grad()
def convert(eng,sl,r,heads,n,chk=False,tally=None,bad=None):
    """heads (layer * 32 + head; None: all) of row r go to store 2 after a step: the count is the one the next step decodes with. -> their errors"""
    ss,st=eng.state_store,sl.state['S'];t=int(d170.TT[r])-1;H=W.L[0].H;by={};E=[];last=len(W.L)-1
    for x in (range(len(W.L)*H) if heads is None else sorted(heads)): by.setdefault(x//H,[]).append(x%H)
    if r not in W.sw: W.sw[r]=dict(t=len(sl.items[r]['_gen']),w0=BN.S.writes.get(r,0),E=None,rid=sl.items[r]['x']['rid'])
    for j,hs in by.items():
        d,b,A,B=st[j],W.d[j],ss.lay[j],W.L[j];i=torch.tensor(hs,device=ss.dev);assert int(d['mode'][r])==2 and int(b['mode'][r]) in(-1,2) and not bool(X.hb[j][r,i].any()),('a head goes down once, from a row in store 1',r,j,hs)
        w=slice(None) if chk else slice(r,r+1);k=r if chk else 0;old=[{q:raw(e[q][w]).clone() for q in('codes','aux',*QN)} for e in(d,b)]
        XA=SW.mat(A,d,r,j,t);co,au=encode(ss,XA,j,t);ci,ai=idx(B,hs,ss.dev)
        if chk: Z=torch.zeros_like(XA);Z[i]=XA[i];c2,a2=encode(ss,Z,j,t);ok=torch.equal(c2[ci],co[ci]) and torch.equal(raw(a2[ai]),raw(au[ai]));tally('state head: codes = those of the whole conversion, whatever the other heads hold, bytes',0,ok);ok or bad.append(('conversion depends on other heads',r,j))
        b['codes'][r,ci]=co[ci];b['aux'][r,ai]=au[ai]
        for q in QN: b[q][r][:,i]=d[q][r][:,i]
        W.cs[j][r,i]=0;W.st[j][r,i]=0
        p,v=old[1],old[1]['aux'].view(torch.float16);p['codes'][k,ci]=co[ci];v[k,ai]=au[ai]
        for q in QN: v=p[q].view(b[q].dtype);v[k][:,i]=d[q][r][:,i]
        ok=all(torch.equal(p[q],raw(b[q][w])) and torch.equal(old[0][q],raw(d[q][w])) for q in p)
        if tally: tally('state heads left alone at a conversion, and all other rows = before; store 1 not written, bytes',0,ok)
        ok or bad.append(('bytes of other heads moved',r,j,n))
        X.hb[j][r,i]=True;b['mode'][r]=2;X.ct[r,j,hs]=n
        if bool(X.hb[j][r].all()): d['mode'][r]=-1
        XB=SW.mat(B,b,r,j,t);e=((XB-XA).square().sum((1,2))/XA.square().sum((1,2)).clamp_min(1e-30))[i].cpu().numpy();X.err[r,j,hs]=e;E.append(e)
    XA,XB=SW.mat(ss.lay[last],st[last],r,last,t),SW.mat(W.L[last],W.d[last],r,last,t);V2.U.pend[r]=torch.where(X.hb[last][r][:,None,None],XB,XA)      # two139u's step wrapper holds the kernel's decode of the next step against it
    X.n0+=1;return np.concatenate(E)
def ok(sl,r,hb):
    """row r: hb (layers x heads) = where every head is, and the row modes follow"""
    for j,d in sl.state['S'].items():
        h=X.hb[j][r].cpu().numpy();a,b=(-1 if h.all() else 2),(2 if h.any() else -1)
        if not((h==hb[j]).all() and int(d['mode'][r])==a and int(W.d[j]['mode'][r])==b): return False
    return True
def stored(sl,live):
    for r in live:
        n=int(sl.lens[r]);b=(n-128)//128
        if n%128 or b<1: continue
        for j,d in sl.state['S'].items():
            h=X.hb[j][r].tolist();S=[]
            for L,e in((sl_lay(j),d),(W.L[j],W.d[j])): S.append((L,*(raw(e[q][r]).cpu().numpy() for q in('codes','aux')),*(raw(e[q][r].transpose(0,1)).cpu().numpy() for q in('qp','qv')),*(raw(e[q][r].transpose(0,1)).cpu().numpy() for q in('qps','qvs'))))
            for i,x in enumerate(h):
                L,co,au,*Q=S[x];_,c,a,nb,na=L.heads[i];z=zlib.crc32(co[c:c+nb]);z=zlib.crc32(au[2*a:2*(a+na)],z)
                for q in Q: z=zlib.crc32(q[i],z)
                X.crc[r,b,j,i]=z
def sl_lay(j): return X.eng.state_store.lay[j]
def finish(out,p,la,want):
    """want [row, layer, head]: cached tokens at the conversion by the driver's ledger, -1 never, the prompt where store 2 has the head from the start. -> failures"""
    bad=[];N=len(p);nl=len(W.L);f=lambda D,z:torch.stack([D[q][z] if z is not None else D[q] for q in range(nl)],1)[...,0].cpu().numpy();a,b=f(C.CS,1),f(W.cs,None);P,L=np.array(p)[:,None,None],np.array(la)[:,None,None];ct=X.ct
    if not (ct==want).all(): bad.append(('conversions are not the table',[tuple(map(int,v)) for v in np.argwhere(ct!=want)[:4]]))
    na=np.where(ct<0,L-P,ct-P);nb=np.where(ct<0,0,L-ct)
    for nm,x,y in(('first',a,na),('second',b,nb)):
        if not (x==y).all(): bad.append((f'codec writes of single heads, {nm} store',[(*map(int,v),float(x[tuple(v)]),int(y[tuple(v)])) for v in np.argwhere(x!=y)[:4]]))
    c=np.where((ct[:,-1]>=0).any(-1),np.array(la)-np.where(ct[:,-1]<0,1<<40,ct[:,-1]).min(-1),0)
    if not (W.cnt.cpu().numpy()==c).all(): bad.append(('steps of store 2 counted in the graph',W.cnt.tolist(),c.tolist()))
    if V2.U.first[0]: bad.append(('kernel decode after a conversion',V2.U.first))
    part=int(((ct>=0).any((1,2))&(ct<0).any((1,2))).sum());print(f'[s158] {N} rows, {X.n0} conversions of head groups, {int((ct>P).sum())} heads went down; rows that end with heads in both stores {part}; writes by the kernels, store 1 {int(a.sum())} store 2 {int(b.sum())} head-writes = the table for every single head: {not bad}; kernel decode != torch decode in the first step after a conversion: {V2.U.first[0]} of {V2.U.first[1]} values',flush=True)
    bits=np.array([[sl_lay(j).bits,W.L[j].bits] for j in range(nl)])
    for w in sorted(set(bits[:,1].ravel().tolist())):
        x=X.err[:,bits[:,1]==w];x=x[np.isfinite(x)]
        if x.size: print(f'[s158] {w} bit: {x.size} encodes, relative squared error median {np.median(x):.5f} p99 {np.percentile(x,99):.5f} max {x.max():.5f}',flush=True)
    s=(bits[:,0]==bits[:,1])[None]&np.isfinite(X.err)
    if (X.err[s.nonzero()]>SW.LIM[8][0]).any(): bad.append(('re-encode at the same width',float(X.err[s.nonzero()].max())))
    np.savez_compressed(out+'.s158.npz',ct=ct,err=X.err.astype(np.float32),bits=bits,hcrc=X.crc if X.crc is not None else np.zeros(0),plen=p,last=la);return bad
