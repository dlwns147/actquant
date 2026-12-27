"""state159b.py (step 159 B): state158.py with MIDDLE stores: a head goes 8 bit -> 6 -> 4 -> its last width, each step at its own token. Imported by joint159b.py only; state158.py, kern158.py, sw194.py, two139u.py are imported, not edited.
STORES  0 = first (U8 + U8h), 1 = last (HX1017 + HX1017_u2), 2, 3, .. = the spec's 'mid' = [[plan, constants], ..], each of ONE width in all heads (U6 + U6h, U4 + U4h), allocated by sw194.alloc before the graph is captured: own codes, scales, queue, mode, counts.
  X.at[layer][row, head] (int8) = the store the head lives in. Gate of store k = its row mode where at == k, else -1, made in the graph from tensors changed in place; a head is live in exactly one store, so the shared scratches (T / X', M0) are never written twice
  A step = the four launches of every middle store, those of the last store, then cmp191.step_cmp on the first (its fp32 launch and d170.after once). No kernel is new. mid = [] : launches and bytes of state158.py
  loss     x [layer, head] <= 0 of the constants' file: before every write the stored matrix of a head IN THIS STORE is scaled by 1 + x (column scales in place, as rcmp78.py / joint149.py): how a middle width gets the forgetting of the last plan (con159b.py)
  convert  a group (heads, w) goes to width w (None: last). The matrix is decoded from the codes of the store each head is in, encoded once by ls126._write with the new store's width and weights at phase TT - 1; the FP8 queue is copied from the head's own store. From the next write on the new store's constants act: they carry the same law
  X.use[k] = heads the middle store k may hold: last width below it and constants that serve the head ('use' in the constants' file)
CHECKS as state158.py, for every store: other heads and rows and the stores left untouched at a conversion; kernel decode = torch decode of whichever store each head is in; writes counted by the kernels per row, layer, head and store = the table
OUT.s159.npz: ct [row, layer, head] token of the conversion to the last store (-1 never), arr [store, row, layer, head] token of arrival in each store (-1 never), err [store, ..], bits [layer, store, head], hcrc [row, blocks, layer, head] crc32 of the head's codes, scales, queue in its own store, last, plen"""
import os,types,zlib,numpy as np,torch
import state158 as S8
V2,K,R,SW,W,C,BN,BR,d170,QN,raw,cost,idx=(getattr(S8,k) for k in('V2','K','R','SW','W','C','BN','BR','d170','QN','raw','cost','idx'))
class X: at=[];g={};dA={};arr=None;err=None;crc=None;eng=None;n0=0;M=[];wid=[];use=[];names=[]
def stores(st): return [(X.eng.state_store.lay,st)]+[(m.L,m.d) for m in(W,*X.M)]
def gates(q,d):
    for k,e in enumerate((d,W.d[q],*(m.d[q] for m in X.M))): X.g[k,q].copy_(e['mode'][:,None]).masked_fill_(X.at[q]!=k,-1)
    return [X.g[k,q] for k in range(2+len(X.M))]
def lossmap(L,x,dev):
    """[NA] x of the head at its column scales, 0 elsewhere; [NA] the head of every entry"""
    f=torch.zeros(L.NA,device=dev);i=torch.zeros(L.NA,dtype=torch.long,device=dev)
    for h,(b,co,ao,nb,na) in enumerate(L.heads): assert 2<b<16 and na==256;f[ao+128:ao+256]=float(x[h]);i[ao:ao+256]=h
    return f,i
def lose(w,g,j): f,i=w.F[j];a=w.d[j]['aux'];a.copy_(a.float().mul_(1+f*(g>=2)[:,i]))
def launch(w,g,GS,j,qc,kc,vc,gc,bc,o,SS,l2,m,Hh,Hk,DK,DV,MM,NW,NWC,PER):
    B,b=w.L[j],w.d[j];SW.K9.m0(B,b,C.BUF['Y'],g,d170.TT,j,d170.DM)
    GS.step(qc,kc,vc,gc,bc,o,B,b,SS,B.xcls,l2,m,Hh,Hk,DK,DV,MM,NW=NW,nw=NWC,per=PER,mode=g.clamp(max=1),msel=1,chk=True,**d170.kw(j,b))
    SW.K9.comp(B,b,SS,C.BUF['Y'],kc,gc,bc,w.co[j],w.cs[j],g,d170.TT,w.kap,w.tau,j,d170.DM,l2,Hk)
    SW.G9.step(B,b,SS,g,d170.TT,BN.S.ut[j],w.st[j],BN.LAM,j,d170.DM)
def step159(GS,s,j,qc,kc,vc,gc,bc,o,L,d,SS,l2,m,Hh,Hk,DK,DV,MM,NW,NWC,PER):
    assert m==d['mode'].shape[0] and Hh==L.H and not C.KEEP_T and getattr(GS,'_sts',K._sts) is K._sts
    if 'Y' not in C.BUF: C.BUF['Y']=torch.zeros_like(SS)
    G=gates(j,d)
    if j not in X.dA: X.dA[j]=dict(d,mode=X.g[0,j])      # one dict a layer for good: ls126.lay32 caches by its id
    D=X.dA[j];assert D['codes'] is d['codes'] and D['f32'] is d['f32']
    for w,g in zip((*X.M,W),(*G[2:],G[1])):
        if w is not W: lose(w,g,j)
        launch(w,g,GS,j,qc,kc,vc,gc,bc,o,SS,l2,m,Hh,Hk,DK,DV,MM,NW,NWC,PER)
    if j==len(W.L)-1: W.cnt.add_((W.d[j]['mode']>=2).int())
    C.step_cmp(GS,s,j,qc,kc,vc,gc,bc,o,L,D,SS,l2,m,Hh,Hk,DK,DV,MM,NW,NWC,PER)
def middle(ss,n,name,planA,planM,co,kt,use,x=None):
    """one more second store, by sw194.alloc itself (its class W put aside for the call)"""
    w=type('W_'+name,(),dict(L={},d={},co={},cs={},st=None,cnt=None,stub=None,kap=0.,tau=0.,bits=None));keep=SW.W;SW.W=w
    try: SW.alloc(ss,n,planA,planM,C.CO,co,(C.KAP,C.TAU),kt)
    finally: SW.W=keep
    b={int(v) for q in w.L for v in w.L[q].bits};assert len(b)==1 and use.shape==(len(w.L),w.L[0].H),('a middle store has one width',b);w.wid=b.pop();X.M.append(w);X.wid.append(w.wid);last=np.array([W.L[q].bits for q in range(len(W.L))]);assert not (use&(last>=w.wid)).any(),'a middle width not above the last one';X.use.append(use);x=np.zeros(use.shape) if x is None else x;assert (x<=0).all() and (x>-.5).all();w.F={q:lossmap(w.L[q],x[q],ss.dev) for q in w.L};X.names.append(name)
def alloc(ss,n):
    nl=len(W.L);H=W.L[0].H;dev=ss.dev;X.at=[torch.zeros(n,H,dtype=torch.int8,device=dev) for _ in range(nl)];X.g={(k,q):torch.full((n,H),-1,dtype=torch.int32,device=dev) for k in range(2+len(X.M)) for q in range(nl)};X.dA={};X.arr=np.full((2+len(X.M),n,nl,H),-1,np.int64);X.arr[0]=0;X.err=np.full((2+len(X.M),n,nl,H),np.nan);X.crc=None
    assert X.wid==sorted(X.wid,reverse=True) and all(w<8 for w in X.wid)
def clear(): X.M,X.wid,X.use,X.names=[],[],[],[]
def pplan(f): return torch.load(f,map_location='cpu',weights_only=False)['plan']
def build_mid(ss,n,mid):
    clear();d=os.path.dirname(os.environ['E168_PLAN'])
    for p,c in mid:
        Z=np.load(C.coef_path(c));assert str(Z['plan'])==p and 'use' in Z.files,('constants of another plan, or without the list of heads they serve',p,c)
        middle(ss,n,p,pplan(os.environ['E168_PLAN']),pplan(os.path.join(d,p+'.pt')),np.stack([Z[x] for x in('ah','bh','ch')],-1).astype(np.float32),(float(Z['kap']),float(Z['tau'])),Z['use'].astype(bool),Z['x'])
def install(n,mid=()):
    """after two139u.install0"""
    K.install();R.ls126.step_ls=step159;b0=BN.EI.build;own0=V2.own;rt0=BN.retire
    def build(*a,**k): eng,ctx=b0(*a,**k);X.eng=eng;build_mid(eng.state_store,n,mid);alloc(eng.state_store,n);return eng,ctx
    def own(stA,r,sl):
        own0(stA,r,sl);X.arr[0,r]=-1;X.arr[1,r]=int(sl.lens[r])
        for h in X.at: h[r]=1
    def retire(r,stA):
        rt0(r,stA)
        for m in X.M:
            for b in m.d.values(): b['mode'][r]=-1
    BN.EI.build=build;V2.own=own;BN.retire=retire
def midcost(): return [sum((cost(m.L[q]) for q in range(len(m.L))),[]) for m in X.M]
def encode(w,XA,j,t,dev):
    """state158.encode for the store w"""
    B=w.L[j];d=dict(codes=torch.zeros(1,B.NB,dtype=torch.uint8,device=dev),aux=torch.zeros(1,B.NA,dtype=torch.float16,device=dev),f32=XA[None].clone());keep=dict(d170.CUR);d170.CUR.update(layer=j,t=t)
    try: R.ls126._write(w.stub,{'S':{j:d}},[torch.tensor([0],device=dev)])
    finally: d170.CUR.update(keep)
    return d['codes'][0],d['aux'][0]
def own_mat(P,r,j,t,loss=False):
    """matrix of every head of row r decoded from the store it lives in; loss: as the kernel reads it in the next write"""
    at=X.at[j][r];o=None
    for k in sorted(set(at.tolist())):
        L,d=P[k];d=d[j]
        if loss and k>1: a=d['aux'][r];d=dict(codes=d['codes'][r:r+1],aux=(a.float()*(1+X.M[k-2].F[j][0])).to(a.dtype)[None]);m=SW.mat(L[j],d,0,j,t)
        else: m=SW.mat(L[j],d,r,j,t)
        o=m if o is None else torch.where((at==k)[:,None,None],m,o)
    return o
@torch.no_grad()
def convert(eng,sl,r,g,n,chk=False,tally=None,bad=None):
    """g = None (all heads, last store) | list of heads (last store) | (heads, width or None). heads = layer * 32 + head. -> their errors"""
    heads,w=g if isinstance(g,tuple) else (g,None);to=1 if w is None else 2+X.wid.index(w);ss,st=eng.state_store,sl.state['S'];t=int(d170.TT[r])-1;H=W.L[0].H;by={};E=[];last=len(W.L)-1;P=stores(st);T=(None,W,*X.M)[to];B,D=P[to]
    for x in (range(len(W.L)*H) if heads is None else sorted(heads)): by.setdefault(x//H,[]).append(x%H)
    if r not in W.sw: W.sw[r]=dict(t=len(sl.items[r]['_gen']),w0=BN.S.writes.get(r,0),E=None,rid=sl.items[r]['x']['rid'])
    W8=lambda k,j,h:8 if k==0 else P[k][0][j].bits[h]
    for j,hs in by.items():
        i=torch.tensor(hs,device=ss.dev);fr=X.at[j][r,i].tolist();assert all(k!=1 and k!=to and (W8(to,j,h)<W8(k,j,h) or to==1) for k,h in zip(fr,hs)) and (to==1 or X.use[to-2][j,hs].all()),('a head goes down only, to a width it may have',r,j,hs,fr,to)
        assert all(int(P[k][1][j]['mode'][r])==2 for k in fr) and int(D[j]['mode'][r]) in(-1,2)
        s=slice(None) if chk else slice(r,r+1);k0=r if chk else 0;old=[{q:raw(e[j][q][s]).clone() for q in('codes','aux',*QN)} for _,e in P]
        XA=own_mat(P,r,j,t);co,au=encode(T,XA,j,t,ss.dev);ci,ai=idx(B[j],hs,ss.dev);b=D[j]
        if chk: Z=torch.zeros_like(XA);Z[i]=XA[i];c2,a2=encode(T,Z,j,t,ss.dev);ok=torch.equal(c2[ci],co[ci]) and torch.equal(raw(a2[ai]),raw(au[ai]));tally('state head: codes = those of the whole conversion, whatever the other heads hold, bytes',0,ok);ok or bad.append(('conversion depends on other heads',r,j))
        b['codes'][r,ci]=co[ci];b['aux'][r,ai]=au[ai];p=old[to];v=p['aux'].view(torch.float16);p['codes'][k0,ci]=co[ci];v[k0,ai]=au[ai]
        for k in sorted(set(fr)):      # queue: from the head's own store
            ik=i[[z for z,a in enumerate(fr) if a==k]]
            for q in QN: y=P[k][1][j][q][r][:,ik].clone();b[q][r][:,ik]=y;p[q].view(b[q].dtype)[k0][:,ik]=y
        T.cs[j][r,i]=0;T.st[j][r,i]=0
        ok=all(torch.equal(a[q],raw(e[j][q][s])) for a,(_,e) in zip(old,P) for q in a)
        if tally: tally('state heads left alone at a conversion, and all other rows = before; the other stores not written, bytes',0,ok)
        ok or bad.append(('bytes of other heads moved',r,j,n))
        X.at[j][r,i]=to;b['mode'][r]=2;X.arr[to,r,j,hs]=n
        for k in set(fr):
            if not bool((X.at[j][r]==k).any()): P[k][1][j]['mode'][r]=-1
        XB=SW.mat(B[j],b,r,j,t);e=((XB-XA).square().sum((1,2))/XA.square().sum((1,2)).clamp_min(1e-30))[i].cpu().numpy();X.err[to,r,j,hs]=e;E.append(e)
    V2.U.pend[r]=own_mat(P,r,last,t,True);X.n0+=1;return np.concatenate(E)      # two139u's step wrapper holds the kernel's decode of the next step against it
def ok(sl,r,at):
    """row r: at (layers x heads) = the store of every head by the ledger, and the row modes follow"""
    P=stores(sl.state['S'])
    for j in range(len(W.L)):
        h=X.at[j][r].cpu().numpy()
        if not (h==np.asarray(at[j]).astype(int)).all() or any(int(e[j]['mode'][r])!=(2 if (h==k).any() else -1) for k,(_,e) in enumerate(P)): return False
    return True
def stored(sl,live):
    P=stores(sl.state['S'])
    for r in live:
        n=int(sl.lens[r]);b=(n-128)//128
        if n%128 or b<1: continue
        for j in range(len(W.L)):
            at=X.at[j][r].tolist();S={}
            for k in set(at): L,e=P[k][0][j],P[k][1][j];S[k]=(L,*(raw(e[q][r]).cpu().numpy() for q in('codes','aux')),*(raw(e[q][r].transpose(0,1)).cpu().numpy() for q in(*QN[::2],*QN[1::2])))
            for i,x in enumerate(at):
                L,co,au,*Q=S[x];_,c,a,nb,na=L.heads[i];z=zlib.crc32(co[c:c+nb]);z=zlib.crc32(au[2*a:2*(a+na)],z)
                for q in Q: z=zlib.crc32(q[i],z)
                X.crc[r,b,j,i]=z
def writes(arr,p,la):
    """writes of every head in every store from the tokens of arrival [store, row, layer, head]; p, la [rows]"""
    P,L=np.array(p)[:,None,None],np.array(la)[:,None,None];a=np.where(arr<0,-1,arr).copy();a[0]=np.where(a[0]>=0,P,-1);o=np.zeros_like(a)
    for k in range(len(a)):
        nx=np.broadcast_to(L,a[k].shape).copy()
        for m in range(len(a)):
            if m!=k: later=(a[m]>=0)&((a[m]>a[k])|((a[m]==a[k])&(k==0)));nx=np.where(later,np.minimum(nx,a[m]),nx)
        o[k]=np.where(a[k]>=0,nx-a[k],0)
    return o
def finish(out,p,la,want,path):
    """want [row, layer, head]: arrival in the last store by the driver's ledger; path {row: [(token, head, width or None)]} of the Tab rows. -> failures"""
    bad=[];nl=len(W.L);f=lambda D,z:torch.stack([D[q][z] if z is not None else D[q] for q in range(nl)],1)[...,0].cpu().numpy();arr=X.arr;w=arr.copy();w[0]=np.where(arr[0]>=0,0,-1);w[1]=want
    if w[2:].size: w[2:]=-1
    for r,q in path.items():
        for n,x,b in q: w[1 if b is None else 2+X.wid.index(b),r,x//32,x%32]=n
    if not (arr==w).all(): bad.append(('conversions are not the table',[tuple(map(int,v)) for v in np.argwhere(arr!=w)[:4]]))
    N=writes(w,p,la);cnt=[f(C.CS,1),f(W.cs,None),*(f(m.cs,None) for m in X.M)]
    for k,x in enumerate(cnt):
        if not (x==N[k]).all(): bad.append((f'codec writes of single heads, store {k}',[(*map(int,v),float(x[tuple(v)]),int(N[k][tuple(v)])) for v in np.argwhere(x!=N[k])[:4]]))
    ct=arr[1];c=np.where((ct[:,-1]>=0).any(-1),np.array(la)-np.where(ct[:,-1]<0,1<<40,ct[:,-1]).min(-1),0)
    if not (W.cnt.cpu().numpy()==c).all(): bad.append(('steps of the last store counted in the graph',W.cnt.tolist(),c.tolist()))
    if V2.U.first[0]: bad.append(('kernel decode after a conversion',V2.U.first))
    print(f'[s159] {len(p)} rows, {X.n0} conversions of head groups; heads that arrived in the last / middle stores {X.wid}: {[int((a>0).sum()) for a in arr[1:]]}; writes by the kernels, stores first / last / middle {[int(x.sum()) for x in cnt]} head-writes = the table for every single head: {not bad}; kernel decode != torch decode in the first step after a conversion: {V2.U.first[0]} of {V2.U.first[1]} values',flush=True)
    bits=np.array([[X.eng.state_store.lay[j].bits,W.L[j].bits,*(m.L[j].bits for m in X.M)] for j in range(nl)])
    for k in range(1,len(arr)):
        for b in sorted(set(bits[:,k].ravel().tolist())):
            x=X.err[k][:,bits[:,k]==b];x=x[np.isfinite(x)]
            if x.size: print(f'[s159] store {k}, {b} bit: {x.size} encodes, relative squared error median {np.median(x):.5f} p99 {np.percentile(x,99):.5f} max {x.max():.5f}',flush=True)
    s=(bits[:,1]==8)[None]&np.isfinite(X.err[1])
    if (X.err[1][s.nonzero()]>SW.LIM[8][0]).any(): bad.append(('re-encode at the same width',float(X.err[1][s.nonzero()].max())))
    for m,nm in zip(X.M,X.names):
        cs=torch.stack([m.cs[q] for q in range(nl)],1).double().sum(0).cpu().numpy();n=cs[...,0]
        if n.sum(): print(f'[s159] {nm}: {int(n.sum())} head-writes; share in which the brake put the plain codes back: mean {cs[...,1].sum()/n.sum():.5f}, largest head {(cs[...,1]/n.clip(1)).max():.4f}',flush=True)
    np.savez_compressed(out+'.s159.npz',ct=ct,arr=arr,err=X.err.astype(np.float32),bits=bits,wid=X.wid,use=np.array(X.use),hcrc=X.crc if X.crc is not None else np.zeros(0),plen=p,last=la);return bad
