"""cut365.py (step 365): the STATE cuts of ONE step done together for rows of the write rule 'each' (driver joint187 = arm X). hook365.py puts it into the driver's text in memory. Nothing existing is edited.
OLD     state159b.convert once a (row, width group), inside it once a layer: whole-layer decode and encode, a copy of all stores of the row for the check, about ten waits for the card; then own_mat + xl_both for the next step's check
NEW     one pass a layer over the heads of all rows cut at this step, all their groups together: decode from the store each head is in, encode a target width at a time, put codes, scales and queue by index. KV cuts: untouched (driver's loop)
        decode, packing and layout are cut346.py's own functions (imported); there is NO FOLD here: under 'each' the stored matrix is rounded at every write, nothing is pending
AS OLD  phase TT - 1 for every head (decode, encode, decode back; 2 bit dithered); PW queue of 8 slots copied byte for byte from the head's own store; cs, st of the store it moves to = 0; row modes; at; arr; err; W.sw; n0; V2.U.pend = stored codes of the
        last layer (the added loss x of joint187 is 0 in every store, so own_mat(loss) and xl_both give the plain decode; hook365.on asserts x = 0). The driver's lines of a row stay the driver's: convert() below hands its conv() the errors
CHECKS  event = a step with state cuts. Events 1 to 3 and every 4th (E346_EVERY; J115_CHK=1: all): codes, scales, queues of every store, row and head that is not cut = before, those cut = what was to be written, bytes; one row, another each time, also
        encoded by the old state159b.encode, bytes. Every event: from / to widths, row modes, use. Next step: two139u holds the kernel's decode against V2.U.pend (every cut row)
OLD WAY for rows not known here (rule 'fill', a cut at a prompt's end): state159b.convert as before; counted in the last line"""
import os,atexit,numpy as np,torch
import d170,cut346 as C6,hook346 as T3
H,KD=32,128;ITEMS=max(1,int(os.environ.get('E346_ITEMS','1024'))//H)*H;EVERY=int(os.environ.get('E346_EVERY','4'))
ZERO=dict(events=0,rows=0,heads=0,groups=0,many=0,checked=0,old_way=0)
class B: n=0;ready={};pend=set();st=dict(ZERO)
def reset(): B.n=0;B.ready={};B.pend=set();B.st=dict(ZERO);C6.reset()
L_=C6.L_
def knows(X,cx):
    """may the groups cx of a row go this way"""
    if d170.DM!=1 or getattr(X,'any_fill',False) or not all(isinstance(g,tuple) and len(g[0]) and isinstance(g[1],(int,np.integer)) and g[1] in X.wid for g in cx): return False
    q=[h for g in cx for h in g[0]];return len(q)==len(set(q))
@torch.no_grad()
def cut(g,eng,sl,todo,CHK):
    """todo [(row, groups)]: all that state159b.convert does to stores and books, group by group and layer by layer; -> {row: [(heads, width, tokens, errors)] in the groups' order}"""
    S=g['S158'];V2=g['V2'];X,W=S.X,S.W;ss,st=eng.state_store,sl.state['S'];dev=ss.dev;P=S.stores(st);nk=len(P);nl=len(W.L);tally,bad=g['tally'],g['J'].bad;QN=S.QN;BN,d=S.BN,S.d170
    if C6.B.bits is None: C6.B.bits=np.array([[list(map(int,p[0][l].bits)) for l in range(nl)] for p in P])
    bits=C6.B.bits;B.n+=1;look=CHK or B.n<=3 or B.n%EVERY==0;eye=todo[B.n%len(todo)][0]
    A=np.concatenate([np.stack([np.full(len(q),r),q//H,q%H,np.full(len(q),2+X.wid.index(w)),np.full(len(q),i)],1) for r,G in todo for i,(q,w) in enumerate((np.array(sorted(q),int),w) for q,w in G)]);R,Ly,Hd,To,Gi=A.T
    rows=np.array([r for r,_ in todo]);nr=np.zeros(int(rows.max())+1,np.int64);nr[rows]=[int(sl.lens[r]) for r in rows]
    AT=torch.stack([X.at[q] for q in range(nl)]).to(torch.int32);Mo=torch.stack([p[1][q]['mode'] for p in P for q in range(nl)]).view(nk,nl,-1).to(torch.int32)
    z=torch.cat([AT.reshape(-1),Mo.reshape(-1),d.TT.to(torch.int32).reshape(-1)]).cpu().numpy();c=np.cumsum([0,AT.numel(),Mo.numel(),d.TT.numel()]);AT,Mo,TT=(z[a:b] for a,b in zip(c[:-1],c[1:]));AT=AT.reshape(nl,-1,H).copy();Mo=Mo.reshape(nk,nl,-1).copy()
    fr=AT[Ly,R,Hd];ph=TT[R].astype(np.int64)-1;wf,wt=bits[fr,Ly,Hd],bits[To,Ly,Hd];use=np.stack(X.use);ok=(fr!=1)&(wt<wf)&use[To-2,Ly,Hd].astype(bool)
    assert ok.all(),('a head goes down only, to a width it may have: row, layer, head, store',A[~ok][:4].tolist(),fr[~ok][:4].tolist());assert (Mo[fr,Ly,R]==2).all() and np.isin(Mo[To,Ly,R],(-1,2)).all(),'row modes'
    for r in rows:
        if r not in W.sw: W.sw[r]=dict(t=len(sl.items[r]['_gen']),w0=BN.S.writes.get(r,0),E=None,rid=sl.items[r]['x']['rid'])
    E=[];EI=[];oks=[];ok2=[]
    for l in np.unique(Ly).tolist():
        q=np.nonzero(Ly==l)[0];q=q[np.lexsort((Hd[q],Gi[q],R[q]))];D=[p[1][l] for p in P]
        if look:
            old=[{n:S.raw(e[n]).clone() for n in('codes','aux',*QN)} for e in D];view=lambda k,n:old[k][n].view(D[k][n].dtype)
            if eye in R[q]: XA0=S.own_mat(P,eye,l,int(TT[eye])-1)
        for s in range(0,len(q),ITEMS):
            i=q[s:s+ITEMS];r,h,p=L_(R[i],dev),L_(Hd[i],dev),L_(ph[i],dev);XA=torch.empty(len(i),KD,KD,device=dev)
            for k in np.unique(fr[i]).tolist(): z=np.nonzero(fr[i]==k)[0];y=L_(z,dev);XA[y]=C6.decode(P,l,k,r[y],h[y],p[y],Hd[i][z])
            XB=torch.empty_like(XA)
            for to in np.unique(To[i]).tolist():
                z=np.nonzero(To[i]==to)[0];y=L_(z,dev);T=X.M[to-2];b=int(bits[to,l,0]);ry,hy=r[y],h[y];co,au=C6.encode(T.stub,l,b,XA[y],hy,p[y]);ci,ai,ps=C6.place(P,to,l,b,dev);ps=ps[hy]
                D[to]['codes'][ry[:,None],ci[ps]]=co;D[to]['aux'][ry[:,None],ai[ps]]=au
                if look: view(to,'codes')[ry[:,None],ci[ps]]=co;view(to,'aux').view(torch.float16)[ry[:,None],ai[ps]]=au
                for k in np.unique(fr[i][z]).tolist():      # queue: from the head's own store
                    u=y[L_(np.nonzero(fr[i][z]==k)[0],dev)];rq,hq=r[u],h[u]
                    for n in QN:
                        D[to][n][rq,:,hq]=D[k][n][rq,:,hq]
                        if look: view(to,n)[rq,:,hq]=view(k,n)[rq,:,hq]
                T.cs[l][ry,hy]=0;T.st[l][ry,hy]=0;XB[y]=C6.decode(P,l,to,ry,hy,p[y],Hd[i][z])
                if look:
                    for gi in np.unique(Gi[i][z][R[i][z]==eye]).tolist():      # one row the old way
                        m=np.nonzero((R[i]==eye)&(Gi[i]==gi))[0];hs=Hd[i][m].tolist();c0,a0=S.encode(T,XA0,l,int(TT[eye])-1,dev);cj,aj=S.idx(P[to][0][l],hs,dev);ok2+=[(c0[cj]!=D[to]['codes'][eye,cj]).any(),(S.raw(a0[aj])!=S.raw(D[to]['aux'][eye,aj])).any()]
            for a in range(0,len(i),H):      # sums over 32 matrices at a time, as the old line
                u=torch.arange(a,a+H,device=dev);u=torch.where(u<len(i),u,torch.full_like(u,a));E.append(((XB[u]-XA[u]).square().sum((1,2))/XA[u].square().sum((1,2)).clamp_min(1e-30))[:len(i)-a])
            EI.append(i);X.at[l][r,h]=L_(To[i],dev).to(X.at[l].dtype);AT[l,R[i],Hd[i]]=To[i]
        if look: oks+=[(a[n]!=S.raw(e[n])).any() for a,e in zip(old,D) for n in a]
        for k in range(nk):      # a store is on where it holds a head
            x=np.unique(R[q][(fr[q]==k)|(To[q]==k)])
            if len(x):
                v=np.where((AT[l,x]==k).any(1),2,-1);y=v!=Mo[k,l,x]
                if y.any(): D[k]['mode'][L_(x[y],dev)]=L_(v[y],dev).to(D[k]['mode'].dtype);Mo[k,l,x[y]]=v[y]
    er=np.empty(len(A),np.float32);er[np.concatenate(EI)]=torch.cat(E).cpu().numpy();n=nr[R];X.arr[To,R,Ly,Hd]=n;X.err[To,R,Ly,Hd]=er
    if look:
        a,b=(not bool(torch.stack(v).any()) if v else True for v in(oks,ok2));B.st['checked']+=1;tally('state heads left alone at a conversion, and all other rows = before; the other stores not written, bytes',0,a);a or bad.append(('bytes of other heads moved',B.n,int(n[0])));tally('c365 one row of a cut also by the old encode: codes and scales the same, bytes',0,b);b or bad.append(('conversion is not the old one',int(eye),B.n))
    # the last layer as the next step's kernel must read it: two139u.py holds it against this
    l=nl-1;rr=np.repeat(rows,H);hn=np.tile(np.arange(H),len(rows))
    for a in range(0,len(rr),ITEMS):
        x,hh=rr[a:a+ITEMS],hn[a:a+ITEMS];r_,h_=L_(x,dev),L_(hh,dev);p=L_(TT[x].astype(np.int64)-1,dev);at=AT[l,x,hh];O=torch.empty(len(x),KD,KD,device=dev)
        for k in np.unique(at).tolist(): z=np.nonzero(at==k)[0];y=L_(z,dev);O[y]=C6.decode(P,l,k,r_[y],h_[y],p[y],hh[z])
        for j in range(0,len(x),H): V2.U.pend[int(x[j])]=O[j:j+H]
    B.pend|=set(rows.tolist());out={};c=0
    for r,G in todo:
        o=out[r]=[]
        for q,w in G: o.append((tuple(sorted(q)),w,int(nr[r]),er[c:c+len(q)]));c+=len(q)
        X.n0+=len(G);B.st['groups']+=len(G)
    B.st['events']+=1;B.st['rows']+=len(todo);B.st['many']+=len(todo)>1;B.st['heads']+=len(A);return out
# ---------------------------------------------------------------- what the driver calls
def ahead(g,s,sl,ev,CHK):
    """in pack(), before the loop over the rows whose blocks ended: the state cuts of all of them. -> ev, unchanged (KV, ledger and lines stay in the driver's loop)"""
    assert not B.ready,('cuts made and not taken by the driver',sorted(B.ready));B.pend.clear();X=g['S158'].X
    todo=[(r,e[5]) for r,e in ev.items() if e[5] and knows(X,e[5])]
    if todo:
        with T3.sec('state'): B.ready=cut(g,s,sl,todo,CHK)
    return ev
def convert(S,eng,sl,r,g,n,chk=False,tally=None,bad=None):
    """in conv(), in place of state159b.convert: the errors of the group already cut; else the old conversion"""
    q=B.ready.get(r)
    if not q: B.pend.discard(r);B.st['old_way']+=1;return S.convert(eng,sl,r,g,n,chk,tally,bad)
    hs,w,m,er=q.pop(0);assert (hs,w,m)==(tuple(sorted(g[0])),g[1],n),('another group than the one cut',r,n,m,w,g[1])
    if not q: del B.ready[r]
    return er
def fresh(r):
    """the pended matrix of row r is already the one the next step decodes"""
    if r in B.pend: B.pend.discard(r);return True
    return False
def report(): n=B.st;print(f"[c365] cuts: events {n['events']}, of them with more than one row {n['many']}; row-events {n['rows']}, heads {n['heads']} in {n['groups']} row-groups, events checked in full {n['checked']}; groups the old way {n['old_way']}; cuts not taken {len(B.ready)}",flush=True)
atexit.register(report)
