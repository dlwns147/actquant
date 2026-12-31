"""cut346.py (step 346): the cuts of ONE step done together, for the driver joint300 (rows of rule FILL). hook346.py puts it into the driver's text in memory; fill300.py, state207.py, pkv179k.py, joint300.py are imported or read, not edited.
OLD     a python loop over rows x (group, layer): 14 ms a (row, layer, width), 142,300 of them in a run of arm G, each with a full decode of 32 heads, six copies of the stores for the check and about ten waits for the card
NEW     state: one pass a layer; its items are single heads (row, head, from, to), decoded a store at a time, pending writes folded, encoded a target width at a time, put back by index. KV: one pass a width and role over all blocks of all rows. Only heads and units that change are read or written
SAME BITS  decode, fold and packing are elementwise; the fit is one program a head (ref163.fit_parts; launched with a multiple of 32 heads, so the compiled kernel is the old one). Two torch calls of the fold may depend on how many heads they get, the sum of squares of a key and k'M (einsum):
        probe() compares them at start, 1 to 32 heads against batches of 64 and 512; where a size disagrees, that call is made with the heads of the old call, group by group. The errors for .s159.npz are summed 32 at a time as before
        KV: page NUMBERS differ from the old run (all rows free pages before any row takes new ones; never more pages than before), contents do not. J.pq (a printed average) may differ in its last digits: summed in other pieces
CHECKS  event = a step with state cuts. Events 1 to 3 and every 4th (E346_EVERY; J115_CHK=1: all): stores of every row and head that is not cut = before, bytes; one row, another each time, also made by the old functions (own_mat, pending, encode), codes and scales the same, bytes
        every event: from / to widths, row modes, use; the kernel's next decode of the last layer = the stored codes (two139u.py), all cut rows
        every 16 blocks a row: stores, modes, KV counts against the ledger, all rows; KV pages read back whole for slot 0 and one slot in 8 in turn (all with J115_CHK=1). Slot 0's lowered units and new block are read back at every event, as before
OLD WAY for rows this file does not know (rule 'each', a queue shorter than 8, PM-KVQ rows, dropped blocks): events() hands them back
PRINT   the same lines as before, one write a step"""
import os,types,numpy as np,torch
import ref163 as RF_,dithlib170 as D,d170,pre126 as PR,packed98 as P8,ls126
import fill300 as F3,pkv179k as PK,hook346 as T3
H,KD=32,128;ITEMS=max(1,int(os.environ.get('E346_ITEMS','1024'))//H)*H;BLOCKS=int(os.environ.get('E346_BLOCKS','512'));EVERY=int(os.environ.get('E346_EVERY','4'))
class B: n=0;pend=set();bits=None;pr=None;pos={};low=None;key=None;eq=None;rb=0;buf=[];st=dict(events=0,heads=0,groups=0,checked=0,rows_old=0,kv_blocks=0,new_blocks=0,read=0,fell=0)
def reset(): B.n=0;B.pend=set();B.bits=None;B.pr=None;B.pos={};B.low=B.key=B.eq=None;B.rb=0;B.buf=[];B.st={k:0 for k in B.st}
def say(x): B.buf.append(x)
def flush():
    if B.buf: print('\n'.join(B.buf),flush=True);B.buf=[]
L_=lambda x,dev:torch.as_tensor(np.ascontiguousarray(x),dtype=torch.long).to(dev)
# ---------------------------------------------------------------- the two calls that may feel the number of heads
SQ=lambda k:(k*k).sum(-1,keepdim=True)
KM=lambda k,A:torch.einsum('hk,hkv->hv',k,A)
def probe(dev):
    g=torch.Generator(device=dev).manual_seed(346);k=torch.randn(512,KD,device=dev,generator=g);k=k*torch.exp(torch.randn(512,1,device=dev,generator=g));A=torch.randn(512,KD,KD,device=dev,generator=g)*torch.exp(torch.randn(512,1,1,device=dev,generator=g));o={}
    for nm,f,x in(('sum',SQ,(k,)),('kM',KM,(k,A))):
        W=f(*x);wide=torch.equal(f(*(v[:64] for v in x)),W[:64]);many=wide and all(torch.equal(f(*(v[a:a+n].clone() for v in x)),W[a:a+n]) for n in range(2,33) for a in(0,37,301));one=wide and all(torch.equal(f(*(v[a:a+1].clone() for v in x)),W[a:a+1]) for a in range(0,512,4));o[nm]=(many,one)
    return o
def asold(nm,f,x,runs):
    """f(*x) with the digits of the old calls; runs [(a, b)]: items one old call took together"""
    many,one=B.pr[nm];m=len(x[0]);y=[]
    if many or one:
        N=64 if m<=64 else 512
        for a in range(0,m,N):
            q=[v[a:a+N] for v in x];n=len(q[0])
            if n<N: q=[torch.cat([v,v[:1].expand(N-n,*v.shape[1:])]) for v in q]
            y.append(f(*q)[:n])
        y=torch.cat(y)
        for a,b in runs:
            if not(one if b-a==1 else many): y[a:b]=f(*(v[a:b].clone() for v in x))
        return y
    return torch.cat([f(*(v[a:b].clone() for v in x)) for a,b in runs])
# ---------------------------------------------------------------- items of one layer: decode, fold, encode
def place(P,k,l,b,dev):
    """bytes of the codes and places of the scales of every head of width b in store k, layer l; head -> line"""
    if (k,l,b) not in B.pos:
        hs,ci,ai=PR._plan(P[k][0][l],dev)[b];q=torch.full((H,),-1,dtype=torch.long,device=dev);q[hs]=torch.arange(len(hs),device=dev);B.pos[k,l,b]=(ci,ai,q)
    return B.pos[k,l,b]
def dith(l,h,ph): return D.dither_quad(ph.long()[:,None,None],D.psi32(D.keys(l,h,KD,KD,h.device)))
def decode(P,l,k,r,h,ph,hn):
    """stored matrices [n, 128, 128] of heads h of rows r in store k, codes written at phase ph (= sw194.mat, head by head); hn = h on the host"""
    dev=r.device;w=B.bits[k][l][hn];O=None;U=np.unique(w)
    for b in U.tolist():
        z=None if len(U)==1 else L_(np.nonzero(w==b)[0],dev);a_,h_,p_=(r,h,ph) if z is None else (r[z],h[z],ph[z]);n=len(a_);d=P[k][1][l];ci,ai,q=place(P,k,l,b,dev);q=q[h_]
        code=P8.unpack_codes(d['codes'][a_[:,None],ci[q]].reshape(n,KD,-1),b).float();a=d['aux'][a_[:,None],ai[q]].float();nr=KD*KD//32 if b==2 else KD
        s=a[:,:nr].reshape(n,KD,-1).repeat_interleave(32 if b==2 else KD,-1)*a[:,None,nr:];m=D.dec_mode(d170.DM,s,code*2-3,dith(l,h_,p_)) if b==2 else s*(code-(2**(b-1)-1))
        if z is None: return m
        O=torch.zeros(len(r),KD,KD,device=dev) if O is None else O;O[z]=m
    return O
def fold(X,l,r,h,cnt,tt,M,gid):
    """fill300.pending of the items; cnt pending writes, tt = TT of the row, gid = the old call an item belonged to (all host)"""
    if not len(cnt) or not int(cnt.max()): return M      # as fill300.pending: before the first step X.Hk is not set and nothing waits (r4446)
    F=X.F[l];Hk=X.Hk;fk=F['fk'][:F['fn'].shape[0]*8*Hk*KD].view(-1,8,Hk,KD);dev=M.device
    for age in range(int(cnt.max()) if len(cnt) else 0,0,-1):
        z=np.nonzero(cnt>=age)[0];g=gid[z];c=[0,*(np.flatnonzero(g[1:]!=g[:-1])+1).tolist(),len(z)];runs=list(zip(c[:-1],c[1:]));zt=L_(z,dev);hs,rs=h[zt],r[zt];p=L_((tt[z]-age)%8,dev)
        k=fk[rs,p,hs//(H//Hk)].float()
        if X.l2: k=k*(1.0/torch.sqrt(asold('sum',SQ,(k,),runs)+1e-6))
        a=torch.exp(F['fg'][rs,p,hs])[:,None,None];bk=F['fb'][rs,p,hs].float()[:,None]*k;v=F['fv'][rs,p,hs].contiguous().view(torch.float8_e4m3fn).float()*F['fvs'][rs,p,hs].float()[:,None]
        A=M[zt];M[zt]=a*(A-bk[:,:,None]*asold('kM',KM,(k,A),runs)[:,None])+bk[:,:,None]*v[:,None]
    return M
def encode(stub,l,b,x,h,ph):
    """codes and scales of matrices x of heads h for a store of width b (= state159b.encode, only these heads)"""
    n=len(x);m=-(-n//H)*H;i=torch.arange(m,device=x.device)%n;y=(x if m==n else x[i])[None].contiguous();w=ls126._plan(stub,l)[1].to(x.device).float()[h[i]].contiguous()
    _,rf,cc,z=RF_.fit_parts(y,torch.full((m,),b,dtype=torch.int32,device=x.device),w,stub.base.group);rf,cc,z=rf[0,:n],cc[0,:n],z[0,:n]
    if b==2: z=D.enc_mode(d170.DM,x,rf*cc[:,None,:],dith(l,h,ph))[0];off=(z+3)/2;rr=rf[...,::32]
    else: off=z+(2**(b-1)-1);rr=rf[...,:1]
    return P8.pack_codes(off,b).reshape(n,-1),torch.cat([rr.half().reshape(n,-1),cc.half().reshape(n,-1)],1)
# ---------------------------------------------------------------- state cuts
def knows(X,r,cx):
    """may the groups of row r go this way"""
    if not cx: return True
    if not(X.any_fill and X.fill[r]) or F3.PHASE=='write' or d170.DM!=1 or not all(isinstance(g,tuple) and g[1] is not None and g[1][0]<8 and set(g[1][1])=={8} for g in cx): return False
    q=[h for g in cx for h in g[0]];return len(q)==len(set(q))
@torch.no_grad()
def convert(g,eng,sl,todo,CHK):
    """todo [(row, groups)] -> {row: [errors a group, heads ascending]}; all that fill300.convert did to stores and books"""
    S=g['S158'];J,V2=g['J'],g['V2'];X,W=S.X,S.W;ss,st=eng.state_store,sl.state['S'];dev=ss.dev;P=S.stores(st);nk=len(P);nl=len(W.L);tally,bad=g['tally'],J.bad
    if B.bits is None: B.bits=np.array([[list(map(int,p[0][l].bits)) for l in range(nl)] for p in P])
    if B.pr is None: B.pr=probe(dev);say(f'[c346] calls that may feel the number of heads, as one batch: 2 to 32 heads same {({k:v[0] for k,v in B.pr.items()})}, single heads same {({k:v[1] for k,v in B.pr.items()})}; what is not the same is called group by group')
    B.n+=1;look=CHK or B.n<=3 or B.n%EVERY==0;eye=todo[B.n%len(todo)][0]
    A=np.concatenate([np.stack([np.full(len(q),r),q//H,q%H,np.full(len(q),2+X.wid.index(w[0])),np.full(len(q),i)],1) for r,G in todo for i,(q,w) in enumerate((np.array(sorted(q)),w) for q,w in G)]);R,Ly,Hd,To,Gi=A.T
    rows=np.array([r for r,_ in todo]);nr=np.zeros(int(rows.max())+1,np.int64);nr[rows]=[int(sl.lens[r]) for r in rows]
    AT,FN,PH=(torch.stack([v[q] for q in range(nl)]).to(torch.int32) for v in(X.at,[f['fn'] for f in X.F],[f['ph'] for f in X.F]));Mo=torch.stack([p[1][q]['mode'] for p in P for q in range(nl)]).view(nk,nl,-1)
    z=torch.cat([AT.reshape(-1),FN.reshape(-1),PH.reshape(-1),Mo.reshape(-1).to(torch.int32),d170.TT.to(torch.int32).reshape(-1)]).cpu().numpy();c=np.cumsum([0,AT.numel(),FN.numel(),PH.numel(),Mo.numel(),d170.TT.numel()]);AT,FN,PH,Mo,TT=(z[a:b] for a,b in zip(c[:-1],c[1:]));AT,FN,PH=(v.reshape(nl,-1,H) for v in(AT,FN,PH));Mo=Mo.reshape(nk,nl,-1).copy();AT=AT.copy()
    fr,cnt,tt=AT[Ly,R,Hd],FN[Ly,R,Hd].astype(np.int64),TT[R].astype(np.int64);wf,wt=B.bits[fr,Ly,Hd],B.bits[To,Ly,Hd];use=np.stack(X.use)
    assert ((fr!=1)&(wt<wf)).all() and use[To-2,Ly,Hd].all(),('a head goes down only',A[~((fr!=1)&(wt<wf)&use[To-2,Ly,Hd])][:4]);assert (Mo[fr,Ly,R]==2).all() and np.isin(Mo[To,Ly,R],(-1,2)).all(),'row modes'
    ph0=np.where(PH[Ly,R,Hd]>=0,PH[Ly,R,Hd],tt-1-cnt);te=ph0+(cnt>0);gid=(R*4096+Gi).astype(np.int64);E=[];EI=[];oks=[];ok2=[]
    for r in rows:
        if r not in W.sw: W.sw[r]=dict(t=len(sl.items[r]['_gen']),w0=S.BN.S.writes.get(r,0),E=None,rid=sl.items[r]['x']['rid'])
    for l in np.unique(Ly).tolist():
        q=np.nonzero(Ly==l)[0];q=q[np.lexsort((Hd[q],gid[q]))];F=X.F[l]
        if look: old=[{n:S.raw(p[1][l][n]).clone() for n in('codes','aux',*S.QN)} for p in P];T_=int(TT[eye]);XA0=S.own_mat(P,eye,l,T_-1)
        s=0
        while s<len(q):      # pieces end where an old call ended
            e=min(len(q),s+ITEMS)
            while e<len(q) and gid[q[e]]==gid[q[e-1]]: e+=1
            i=q[s:e];s=e;r,h=L_(R[i],dev),L_(Hd[i],dev);p0,p1=L_(ph0[i],dev),L_(te[i],dev);XA=torch.empty(len(i),KD,KD,device=dev)
            for k in np.unique(fr[i]).tolist(): z=np.nonzero(fr[i]==k)[0];y=L_(z,dev);XA[y]=decode(P,l,k,r[y],h[y],p0[y],Hd[i][z])
            XA=fold(X,l,r,h,cnt[i],tt[i],XA,gid[i]);XB=torch.empty_like(XA)
            for to in np.unique(To[i]).tolist():
                z=np.nonzero(To[i]==to)[0];y=L_(z,dev);T=X.M[to-2];b=int(B.bits[to,l,0]);ry,hy=r[y],h[y];co,au=encode(T.stub,l,b,XA[y],hy,p1[y]);ci,ai,ps=place(P,to,l,b,dev);ps=ps[hy];d=P[to][1][l]
                d['codes'][ry[:,None],ci[ps]]=co;d['aux'][ry[:,None],ai[ps]]=au;T.cs[l][ry,hy]=0;T.st[l][ry,hy]=0;XB[y]=decode(P,l,to,ry,hy,p1[y],Hd[i][z])
                if look:
                    o=old[to];o['codes'][ry[:,None],ci[ps]]=co;o['aux'].view(torch.float16)[ry[:,None],ai[ps]]=au
                    for gi in np.unique(Gi[i][z][R[i][z]==eye]).tolist():      # one row the old way
                        m=np.nonzero((R[i]==eye)&(Gi[i]==gi))[0];hs=Hd[i][m];ht=torch.tensor(hs,device=dev);x=XA0.clone();x[ht]=F3.pending(x[ht],l,int(eye),ht,torch.tensor(cnt[i][m],device=dev))
                        for tv in np.unique(te[i][m]).tolist(): c0,a0=S.encode(T,x,l,int(tv),dev);cj,aj=S.idx(P[to][0][l],hs[te[i][m]==tv].tolist(),dev);ok2+=[(c0[cj]==d['codes'][eye,cj]).all(),(S.raw(a0[aj])==S.raw(d['aux'][eye,aj])).all()]
            for a in range(0,len(i),H):      # sums over 32 matrices at a time, as the old line
                u=torch.arange(a,a+H,device=dev);u=torch.where(u<len(i),u,torch.full_like(u,a));E.append(((XB[u]-XA[u]).square().sum((1,2))/XA[u].square().sum((1,2)).clamp_min(1e-30))[:len(i)-a])
            EI.append(i);F['fn'][r,h]=0;F['ph'][r,h]=p1.to(torch.int32);X.at[l][r,h]=L_(To[i],dev).to(X.at[l].dtype);AT[l,R[i],Hd[i]]=To[i]
        if look: oks+=[(a[n]==S.raw(p[1][l][n])).all() for a,p in zip(old,P) for n in a]
        ru=np.unique(R[q]);rt=L_(ru,dev);a=X.at[l][rt];assert all(X.fill[x] for x in ru);X.af[l][rt]=a
        for k in range(nk):      # a store is on where it holds a head
            hit=np.zeros(len(nr),bool);z=q[(fr[q]==k)|(To[q]==k)];hit[R[z]]=True;x=np.nonzero(hit)[0]
            if len(x):
                v=np.where((AT[l,x]==k).any(1),2,-1);y=v!=Mo[k,l,x]
                if y.any(): P[k][1][l]['mode'][L_(x[y],dev)]=L_(v[y],dev).to(P[k][1][l]['mode'].dtype);Mo[k,l,x[y]]=v[y]
    EI=np.concatenate(EI);er=np.empty(len(A),np.float32);er[EI]=torch.cat(E).cpu().numpy();n=nr[R];X.arr[To,R,Ly,Hd]=n;X.err[To,R,Ly,Hd]=er;X.ev+=int(cnt.sum());X.kp+=list(zip(R.tolist(),n.tolist(),(H*Ly+Hd).tolist(),wt.tolist(),[8]*len(A)))
    if look:
        a,b=(bool(torch.stack(v).all()) if v else True for v in(oks,ok2));B.st['checked']+=1;tally('state heads left alone at a conversion, and all other rows = before; the other stores not written, bytes',0,a);a or bad.append(('bytes of other heads moved',B.n,int(n[0])));tally('c346 one row of a cut also by the old functions: codes and scales the same, bytes',0,b);b or bad.append(('conversion is not the old one',int(eye),B.n))
    # the last layer as the next step's kernel must read it: two139u.py holds it against this
    l=nl-1;rt=L_(np.repeat(rows,H),dev);hn=np.tile(np.arange(H),len(rows));f=X.F[l]
    for a in range(0,len(rt),ITEMS):
        r_,h_=rt[a:a+ITEMS],L_(hn[a:a+ITEMS],dev);p=f['ph'][r_,h_].long();p=torch.where(p>=0,p,L_(TT[np.repeat(rows,H)[a:a+ITEMS]]-1,dev)-f['fn'][r_,h_].long());at=AT[l,np.repeat(rows,H)[a:a+ITEMS],hn[a:a+ITEMS]];O=torch.empty(len(r_),KD,KD,device=dev)
        for k in np.unique(at).tolist(): z=np.nonzero(at==k)[0];y=L_(z,dev);O[y]=decode(P,l,k,r_[y],h_[y],p[y],hn[a:a+ITEMS][z])
        for x in range(0,len(r_),H): V2.U.pend[int(rows[(a+x)//H])]=O[x:x+H]
    B.pend|=set(rows.tolist());out={};c=0
    for r,G in todo:
        o=out[r]=[]
        for q,_ in G: o.append(er[c:c+len(q)]);c+=len(q)
        J.nc[r]=J.nc.get(r,0)+len(G);X.n0+=len(G);B.st['groups']+=len(G)
    B.st['events']+=1;B.st['heads']+=len(A);return out
def tell(g,sl,r,G,es,last):
    """the driver's lines of a row"""
    J=g['J'];L=J.led[r];n=int(sl.lens[r]);kv=f"KV blocks at 4 / 3 / 2 bit {[L.b.count(w) for w in(4,3,2)]}, ledger {L.now()}, relative squared error median ";rid=J.rows[r]['rid']
    for (q,w),e in zip(G,es): say(f'[s159] row {r} {rid}: {len(e)} state heads to {str(w[0])+" bit, K "+str(sorted(set(w[1])))} at {n} tokens, {kv}{np.median(e):.5f}')
    if last: e=es[-1];say(f'[j107] row {r} {rid}: state converted at {n} tokens, {kv}{np.median(e):.5f} max {e.max():.5f}')
def fresh(r):
    """the pended matrix of row r is already the one the next step decodes"""
    if r in B.pend: B.pend.discard(r);return True
    return False
# ---------------------------------------------------------------- KV
def pages(st,I,o,cols): return st.t(st.h[I[0],I[1],I[2],I[3],6*o:6*o+6][:,cols])
def ensure(st,a,r,h,k,o,w):
    """pkv179k.Store.ensure for one block of units of many rows"""
    m=len(a);W,c=st.w[a,r,h,o],st.n[a,r,h,o];assert w in(2,3,4) and (k+1<=st.NB).all() and ((c==k)&((W==w)|(c==0))).all(),('one width a unit, no gaps',o,w)
    if st.nf[1]<m: st._take(1,m)      # raises before anything is taken
    e=np.zeros((m,6),np.int32);e[:,:w]=st._take(0,m*w).reshape(m,w);e[:,4]=st._take(1,m);st.h[a,r,h,k,6*o:6*o+6]=e;st.w[a,r,h,o]=w;st.n[a,r,h,o]=k+1
@torch.no_grad()
def kv(g,s,sl,rows,CHK):
    """rows [(row, number of its new block)]: old blocks down, then every row's new block (pkv179k.lowers and new, all rows at once)"""
    J=g['J'];st=J.ov;dev=st.dev;nh=PK.H;Rw=np.array([r for r,_ in rows]);Kw=np.array([k for _,k in rows]);see=[r for r,_ in rows if CHK or r==0];ev={};tab=J.led[int(Rw[0])];k_of=dict(rows)
    for r,k in rows:
        L=J.led[r];assert L.nc==128*(k+1),(r,k,L.nc);e,L.ev=L.ev,[]
        for ro,l,hs,w in e: ev.setdefault((-w,ro),[]).extend((l,r,h) for h in hs)
    see=[r for r in see if any(u[1]==r for U in ev.values() for u in U)];old={r:{(i,o):st.pages(o,i,r,0,k_of[r]) for i in st.layers for o in 'KV'} for r in see if k_of[r]};nv={r:PK.W9.nv(J.led[r].nc) for r,_ in rows}
    for (w,ro),U in sorted(ev.items()):
        w=-w;o=PK.RO[ro];a,r,h=np.array(U).T;n=st.n[a,r,h,o];z=n>0;a,r,h,n=a[z],r[z],h[z],n[z];assert w in(2,3) and (st.w[a,r,h,o]==w+1).all(),('not lower',ro,w)
        if not len(a): continue
        A,R,Hh=(np.repeat(v,n) for v in(a,r,h));Bk=np.concatenate([np.arange(v) for v in n]);lim=128*np.repeat(n,n) if ro=='K' else np.array([nv[int(x)] for x in R]);B.st['kv_blocks']+=len(A)
        for c in range(0,len(A),BLOCKS):
            I=tuple(v[c:c+BLOCKS] for v in(A,R,Hh,Bk));p=pages(st,I,o,[*range(w+1),4]);x=PK.dec(st.C[p[:,:w+1]],st.S[p[:,w+1]],ro,w+1);co,sd=PK.enc(PK.mid(x,ro,w),ro,w);st.C[p[:,:w]]=co;st.S[p[:,w+1]]=sd;y=PK.dec(co,sd,ro,w)
            q=128*st.t(I[3])[:,None]+torch.arange(128,device=dev);q=((q>0)&(q<st.t(lim[c:c+BLOCKS])[:,None]))[...,None];PK.sums(J,tab,ro,w,x*q,y*q)
            for z in np.nonzero(np.isin(I[1],see))[0].tolist(): old[int(I[1][z])][st.layers[I[0][z]],ro][int(I[2][z]),int(I[3][z])]=y[z]
        st._give(0,st.h[A,R,Hh,Bk,6*o+w]);st.h[A,R,Hh,Bk,6*o+w]=0;st.w[a,r,h,o]=w
    m=len(rows);W0=np.array([J.led[r].wu[:H] for r in Rw]);W1=np.stack([PK.widths(J.led[r]) for r in Rw]);keep={r:torch.empty(H,128,PK.D,dtype=PK.BF,device=dev) for r in Rw.tolist() if CHK or r==0};wk=[sl.cache.layers[i].wk for i in s.att]
    for w0,w1 in sorted({*zip(W0.ravel().tolist(),W1[:,:H].ravel().tolist())}):
        z,u=np.nonzero((W0==w0)&(W1[:,:H]==w1));a,h=np.divmod(u,nh);ensure(st,a,Rw[z],h,Kw[z],0,w1)
        for c in range(0,len(z),BLOCKS):
            zc,ac,hc=z[c:c+BLOCKS],a[c:c+BLOCKS],h[c:c+BLOCKS];rc,kc=Rw[zc],Kw[zc];x=torch.empty(len(zc),128,PK.D,dtype=wk[0].dtype,device=dev)
            for l in np.unique(ac).tolist(): q=np.nonzero(ac==l)[0];v=wk[l];assert v.shape[1:]==(nh,256,PK.D);x[st.t(q)]=v.view(-1,nh,2,128,PK.D)[st.t(rc[q]),st.t(hc[q]),st.t(kc[q]%2)]
            e=PK.enc(x,'K',w0);f=st.t(kc==0).bool()[:,None,None]&(torch.arange(128,device=dev)[None,:,None]==0)
            for w in range(w0-1,w1-1,-1): v=PK.dec(*e,'K',w+1);e=PK.enc(PK.mid(v,'K',w),'K',w);PK.sums(J,tab,'K',w,v*~f,PK.dec(*e,'K',w)*~f)
            p=pages(st,(ac,rc,hc,kc),0,[*range(w1),4]);st.C[p[:,:w1]]=e[0];st.S[p[:,w1]]=e[1]
            for r in keep:
                q=np.nonzero(rc==r)[0]
                if len(q): y=st.t(q);keep[r][st.t(u[c:c+BLOCKS][q])]=PK.dec(e[0][y],e[1][y],'K',w1)
    for w in np.unique(W1[:,H:]).tolist(): z,u=np.nonzero(W1[:,H:]==w);a,h=np.divmod(u,nh);ensure(st,a,Rw[z],h,Kw[z],1,int(w))
    w,n=st.w[:,Rw].astype(np.int64),st.n[:,Rw].astype(np.int64);st.by[Rw]=(n*(w*PK.CP+PK.SP)).sum((0,2,3));a,b=(0 if ev else int(Kw.min())),int(Kw.max())+1;t=st.t(Rw);st.tab[:,t,:,a:b]=torch.from_numpy(np.ascontiguousarray(st.h[:,Rw,:,a:b])).to(dev);st.wt[:,t]=torch.from_numpy(np.ascontiguousarray(st.w[:,Rw])).to(dev);st.ver[Rw]+=1;B.st['new_blocks']+=m
    for r in old: ok=all(torch.equal(x,st.pages(o,i,r,0,k_of[r])) for (i,o),x in old[r].items());g['tally']('pkv179k lowering: pages = coded values, every other unit of the row untouched',0,ok);ok or J.bad.append(('pkv179k lowering',r,k_of[r]))
    for r,x in keep.items(): k=k_of[r];y=torch.stack([st.pages('K',i,r,k,k+1)[:,0] for i in s.att]).reshape(H,128,PK.D);ok=torch.equal(x,y);g['tally']('pkv179k new K block: pages = its codes',0,ok);ok or J.bad.append(('pkv179k new block',r,k))
# ---------------------------------------------------------------- stored against the ledger
def readback(g,s,sl,rows,CHK):
    """rows [(row, blocks)]"""
    J=g['J'];S=g['S158'];X=S.X;st=J.ov;P=S.stores(sl.state['S']);nl=len(S.W.L);R=[r for r,_ in rows];w=np.stack([np.asarray(J.led[r].where()) for r in R],1)
    z=torch.stack([torch.stack([v[l] for l in range(nl)])[:,R].to(torch.int32) for v in(X.at,X.kq)]).cpu().numpy();M=torch.stack([p[1][l]['mode'][R] for p in P for l in range(nl)]).view(len(P),nl,-1).cpu().numpy();B.rb+=1
    for i,(r,u) in enumerate(rows):
        ok=(z[0,:,i]==w[:,i]%16).all() and (z[1,:,i]==w[:,i]//16).all() and all((M[k,l,i]==2)==(z[0,l,i]==k).any() and M[k,l,i] in(2,-1) for k in range(len(P)) for l in range(nl)) and int(sl.done[r])==128*u and all(sl.rows[r][q][0][0][:2]==(3,3) for q in s.att) and (st.n[:,r]==u).all()
        if (z[1,:,i]!=8).any(): ok=ok and S.ok(sl,r,w[:,i])
        if CHK or r==0 or r%8==B.rb%8: J.chk+=1;B.st['read']+=1;ok=bool(ok) and bool(torch.stack([(st.get(o,i_,r,0,u).float().reshape(PK.H,u,-1).abs().amax((0,2))>0).all() for i_ in s.att for o in 'KV']).all())
        if not ok: J.bad.append(('stored blocks',r,u,u))
# ---------------------------------------------------------------- what the driver calls
def events(g,s,sl,ev,CHK):
    """in pack(), rows whose blocks ended at this step: all of them here, those this file does not know go back to the driver's loop"""
    if not ev: return ev
    J,X=g['J'],g['S158'].X;rest={};take=[]
    for r,e in ev.items():
        n0,n1,a0,a1,dq,cx=e;L=J.led[r];ok=L.j=='Tab' and getattr(L,'unit',False) and L.h and not dq and a1==n1==n0+1 and len(L.slot)==n1 and L.nd==0 and not st_first(J,r) and knows(X,r,cx)
        if ok: take.append((r,n1,cx))
        else: rest[r]=e
    B.st['rows_old']+=len(rest)
    if not take: return rest
    with T3.sec('kv'): kv(g,s,sl,[(r,n1-1) for r,n1,_ in take],CHK);R=[r for r,_,_ in take];t=L_(R,s.dev);J.a2[t]=L_([128*len(J.led[r].slot) for r in R],s.dev).to(J.a2.dtype);J.dr[t]=0
    todo=[(r,cx) for r,_,cx in take if cx]
    if todo:
        with T3.sec('state'): E=convert(g,s,sl,todo,CHK)
        for r,cx in todo: tell(g,sl,r,cx,E[r],True)
    q=[(r,n1) for r,n1,_ in take if CHK or n1%16==0]
    if q:
        with T3.sec('checks'): readback(g,s,sl,q,CHK)
    flush();return rest
def st_first(J,r): return bool(J.ov.p[r])      # an exact first token (PM-KVQ)
def starts(g,s,sl,new,plen,CHK,conv):
    """start(): table entries at the prompt's end. KV goes down row by row as before, the state together"""
    J,X=g['J'],g['S158'].X;todo=[]
    for r in new:
        L=J.led[r]
        if not(L.j=='Tab' and plen[r] in L.tab): continue
        L.act(plen[r]);g['down'](s,r,L,CHK or r==0)
        if not L.cv: continue
        if knows(X,r,L.cv): todo.append((r,L.cv))
        else: B.st['rows_old']+=1;conv(s,sl,r,L.cv,plen[r])
    if todo:
        with T3.sec('state'): E=convert(g,s,sl,todo,CHK)
        for r,cx in todo: tell(g,sl,r,cx,E[r],False)
    flush();return []
def low(X):
    """[slots, layers, heads] store of every head = its latest arrival; made anew only after a cut or with a new row"""
    k=(X.n0,tuple(X.rid))
    if k!=B.key: B.low=X.arr.argmax(0);B.eq=np.stack([B.low==i for i in range(len(X.arr))]).astype(np.int32);B.key=k
    return B.low
def want(XL,items):
    """writes of this step, counted for every row that runs"""
    on=np.array([it is not None for it in items])&XL.on[:len(items)]
    if on.all(): np.add(XL.want,B.eq,out=XL.want)
    else: XL.want[:,on]+=B.eq[:,on]
def report(): n=B.st;print(f"[c346] cuts: {n['events']} events, {n['heads']} heads in {n['groups']} row-groups, events checked in full {n['checked']}; KV blocks lowered {n['kv_blocks']}, new blocks {n['new_blocks']}, rows read back whole {n['read']}; row-events the old way {n['rows_old']}",flush=True)
