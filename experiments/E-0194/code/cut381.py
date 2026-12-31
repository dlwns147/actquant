"""cut381.py (step 381): cut365.cut (state cuts of one step, rules 'each') in ONE pass over all layers and rows. Opt-in: k371c.sh, k365oc.sh, k361c.sh put cut381/ on PYTHONPATH, cut381/sitecustomize.py calls after(cut365). Nothing on disk is edited
WHY     cut365.cut goes layer by layer: 24 times a decode a source store, an encode and a decode back a target width, about 20 small uploads (each waits for the card), a wait in fit_parts, a wait at the start; and every 4th event a copy and a compare of all stores, plus the old conversion of one row
NOW     host: all places worked out in numpy, one pinned upload a piece (ITEMS heads) that does not wait. Card: a gather a (store, layer), then ONE decode a source width, ONE fit + pack + decode back a target width for the heads of all layers, a scatter a (store, layer)
        at, modes, counters: one stacked write. ONE wait an event, at its end: the driver prints the errors right after
SAME BYTES  the formulas of cut346.decode / encode, elementwise; the fit is one program a head, launched with a multiple of 32 heads as before, one width a launch; the errors are summed 32 matrices at a time as before
CHECKS  every event, on the card, read with the errors: X.at of the cut rows = the host ledger X.arr (used in place of reading X.at), row modes; on the host: widths, use. First K381_FIRST (8) events and every K381_EVERY-th (16; J115_CHK=1: all): cut365's full check:
        all stores of all rows = before but for the heads cut (places by cut346.place, not by this file's), one row also by the old own_mat + encode, bytes; a wrong byte goes to J.bad and fails the run. Next step: two139u's kernel decode against V2.U.pend, every cut row, as before
Last line '[cut381] end: ..'; k*c.sh fail a run without it"""
import os,sys,time,atexit,hashlib,inspect,numpy as np,torch
EVERY,FIRST,LOOKL=(int(os.environ.get('K381_'+k,v)) for k,v in(('EVERY','16'),('FIRST','8'),('LOOKL','2')))      # not E381_..: pcache346 takes E<n>_* into the prompt files' key
SHA='22eb9ec8641c871569bf0a5d03a63dac';CB,AB,H,KD=2048,128,32,128;DONE=[]
ZERO=dict(events=0,heads=0,pieces=0,looks=0,uploads=0,waits=0,fits=0,fits_asked=0,plan=0.,launch=0.,wait=0.,look=0.,card=0.,most=0.);N=dict(ZERO)
class T: of=None;fit=None;grid={}
# ---------------------------------------------------------------- places
def tables(C6,X,P,nl,dev):
    """where every head's codes and scales begin, in units of 2048 bytes and 128 scales; row weights of every target store on the card"""
    if T.of is not None and len(T.of)==len(P) and all(a is p[0] for a,p in zip(T.of,P)): return
    q=np.array([[[tuple(map(int,x)) for x in p[0][l].heads] for l in range(nl)] for p in P]);b,co,ao,nb,na=q.transpose(3,0,1,2);NB,NA=(np.array([[getattr(p[0][l],n) for l in range(nl)] for p in P]) for n in('NB','NA'))
    assert np.isin(b,(2,3,4,6,8)).all() and (nb==CB*b).all() and (na==np.where(b==2,640,256)).all() and not (co%CB).any() and not (ao%AB).any() and not (NB%CB).any() and not (NA%AB).any(),'cut381: another layout of codes and scales'
    T.bits,T.co,T.ao,T.nb,T.na=b,co//CB,ao//AB,NB//CB,NA//AB;T.w={k:torch.stack([C6.ls126._plan(X.M[k-2].stub,l)[1].to(dev).float() for l in range(nl)]).view(-1,KD).contiguous() for k in range(2,len(P))};T.of=[p[0] for p in P]
class Up:
    """host index arrays, one upload that does not wait"""
    def __init__(s): s.a=[];s.n=0
    def add(s,x): x=np.asarray(x,np.int64).ravel();s.a.append(x);s.n+=len(x);return len(s.a)-1
    def go(s,dev):
        h=torch.empty(s.n,dtype=torch.long,pin_memory=torch.device(dev).type=='cuda');np.concatenate(s.a,out=h.numpy());s.t=h.to(dev,non_blocking=True).split([len(x) for x in s.a]);N['uploads']+=1
    def __getitem__(s,i): return s.t[i]
def runs(*keys):
    n=len(keys[0]);d=np.zeros(n,bool);d[0]=True
    for k in keys: d[1:]|=k[1:]!=k[:-1]
    a=np.flatnonzero(d).tolist();return list(zip(a,a[1:]+[n]))
span=lambda o,c:o[:,None]+np.arange(c)
def c_at(k,l,r,h,b): return span(r*T.nb[k,l]+T.co[k,l,h],b)
def a_at(k,l,r,h,b): return span(r*T.na[k,l]+T.ao[k,l,h],5 if b==2 else 2)
def q_at(r,h,m): return span(r*m,m)*H+h[:,None]
# ---------------------------------------------------------------- codec, formulas of cut346
def dither(D,plain,lh,p):
    g=T.grid.get(lh.device)
    if g is None: g=T.grid[lh.device]=torch.arange(KD*KD,device=lh.device).view(1,KD,KD)
    return D.dither_quad(p[:,None,None],g if plain else D.psi32(lh[:,None,None]*(KD*KD)+g))      # key = ((64 l + h) 128 + i) 128 + j
def values(C6,b,co,au,d):
    n=len(co);code=C6.P8.unpack_codes(co.reshape(n,KD,-1),b).float();a=au.float()
    if b==2: s=a[:,:512].reshape(n,KD,4,1).expand(n,KD,4,32).reshape(n,KD,KD)*a[:,None,512:];return C6.D.dec_mode(C6.d170.DM,s,code*2-3,d)
    return a[:,:KD,None]*a[:,None,KD:]*(code-(2**(b-1)-1))
def fit(C6,x,b,w,group):
    """ref163.fit_parts, one width b for all: not asking the card whether a width is 2, without its decode (not used here)"""
    R=C6.RF_;f=R.fit_parts;n=len(x);bits=torch.full((n,),b,dtype=torch.int32,device=x.device);N['fits']+=1
    if T.fit is None or T.fit[0] is not f:
        s=inspect.getsource(f);g=None;q=(('def fit_parts(x, bits, w, group=32):','def fit_parts(x, bits, w, group, has_two):'),('    has_two = bool((bits == 2).any())\n',''),('    dec = (rf * cc[:, :, None, :]) * zz\n','    return None, rf, cc, zz\n'))
        if all(s.count(a)==1 for a,_ in q):
            for a,c in q: s=s.replace(a,c)
            o={};exec(compile(s,'<cut381 ref163.fit_parts>','exec'),R.__dict__,o);g=o['fit_parts']
        T.fit=(f,g)
    if T.fit[1] is None: N['fits_asked']+=1;return f(x[None],bits,w,group)[1:]
    return T.fit[1](x[None],bits,w,group,b==2)[1:]
def encode(C6,plain,stub,b,x,w,d):
    n=len(x);m=-(-n//H)*H-n
    if m: x,w=(torch.cat([v,v[:1].expand(m,*v.shape[1:])]) for v in(x,w))
    rf,cc,z=(v[0,:n] for v in fit(C6,x.contiguous(),b,w.contiguous(),stub.base.group))
    if b==2:
        if not plain: z=C6.D.enc_mode(C6.d170.DM,x[:n],rf*cc[:,None,:],d)[0]
        off=(z+3)/2;rr=rf[...,::32]
    else: off=z+(2**(b-1)-1);rr=rf[...,:1]
    return C6.P8.pack_codes(off,b).reshape(n,-1),torch.cat([rr.half().reshape(n,-1),cc.half().reshape(n,-1)],1)
class Read:
    """stored matrices of heads h of rows r in stores k, layers l (host arrays): places first, launches after the upload"""
    def __init__(s,u,k,l,r,h,m=0):
        b=T.bits[k,l,h];o=s.o=np.lexsort((h,r,l,k,b));k,l,r,h,b=(v[o] for v in(k,l,r,h,b));s.lh,s.r=u.add(l*64+h),u.add(r);s.g=[]
        for a,e in runs(b):
            w=int(b[a]);g=[]
            for c,d in runs(k[a:e],l[a:e]): c+=a;d+=a;q=(k[c:d],l[c:d],r[c:d],h[c:d]);g.append((int(k[c]),int(l[c]),u.add(c_at(*q,w)),u.add(a_at(*q,w)),u.add(q_at(r[c:d],h[c:d],m)) if m else None))
            s.g.append((w,a,e,g))
    def go(s,C6,plain,P,u):
        o=[];TT=C6.d170.TT
        for w,a,e,g in s.g:
            co,au=(torch.cat([P[k][1][l][n].view(-1,z).index_select(0,u[i]) for k,l,i in y]).view(e-a,-1) for n,z,y in(('codes',CB,[(k,l,c) for k,l,c,_,_ in g]),('aux',AB,[(k,l,c) for k,l,_,c,_ in g])))
            o.append(values(C6,w,co,au,dither(C6.D,plain,u[s.lh][a:e],TT.index_select(0,u[s.r][a:e]).long()-1) if w==2 else None))
        return o[0] if len(o)==1 else torch.cat(o)
    def queue(s,P,u,n): return torch.cat([(lambda t:t.view(-1,KD) if t.dim()==4 else t.view(-1))(P[k][1][l][n]).index_select(0,u[q]) for _,_,_,g in s.g for k,l,_,_,q in g])
def errors(XA,XB):
    """sums over 32 matrices at a time, as the old line"""
    n=len(XA);o=[];two=((XB-XA).square(),XA.square())
    for a in range(0,n,H): x,y=((v[a:a+H] if a+H<=n else torch.cat([v[a:],v[a:a+1].expand(a+H-n,KD,KD)])).sum((1,2)) for v in two);o.append((x/y.clamp_min(1e-30))[:n-a])
    return o
# ---------------------------------------------------------------- one event
@torch.no_grad()
def cut(g,eng,sl,todo,CHK):
    """todo [(row, groups)] -> {row: [(heads, width, tokens, errors)]}: cut365.cut's stores, books, result"""
    t0=time.perf_counter();C=sys.modules['cut365'];C6=C.C6;B=C.B;S=g['S158'];V2=g['V2'];X,W=S.X,S.W;ss,st=eng.state_store,sl.state['S'];dev=ss.dev;P=S.stores(st);nk=len(P);nl=len(W.L);tally,bad=g['tally'],g['J'].bad;QN=S.QN;BN,TT=S.BN,S.d170.TT
    tables(C6,X,P,nl,dev);cuda=torch.device(dev).type=='cuda';p5=sys.modules.get('d371');plain=bool(p5) and 'encode' in p5.KEEP;m=P[0][1][0]['qps'].shape[1];B.n+=1;look=bool(CHK) or B.n<=FIRST or B.n%EVERY==0;eye=int(todo[B.n%len(todo)][0]);tl=0.
    A=np.concatenate([np.stack([np.full(len(q),r),q//H,q%H,np.full(len(q),2+X.wid.index(w)),np.full(len(q),i)],1) for r,G in todo for i,(q,w) in enumerate((np.array(sorted(q),int),w) for q,w in G)]).astype(np.int64);R,Ly,Hd,To,Gi=A.T
    rows=np.array([r for r,_ in todo]);top=int(rows.max())+1;nr=np.zeros(top,np.int64);nr[rows]=[int(sl.lens[r]) for r in rows]
    AT=np.zeros((nl,top,H),np.int64);AT[:,rows]=X.arr[:,rows].argmax(0).transpose(1,0,2);A0=AT[:,rows].copy()      # store of every head = its latest arrival (the driver's own rule); held against X.at on the card below
    fr=AT[Ly,R,Hd];wf,wt=T.bits[fr,Ly,Hd],T.bits[To,Ly,Hd];ok=(fr!=1)&(wt<wf)&np.stack(X.use)[To-2,Ly,Hd].astype(bool);assert ok.all(),('a head goes down only, to a width it may have: row, layer, head, store',A[~ok][:4].tolist(),fr[~ok][:4].tolist())
    for r in rows:
        if r not in W.sw: W.sw[r]=dict(t=len(sl.items[r]['_gen']),w0=BN.S.writes.get(r,0),E=None,rid=sl.items[r]['x']['rid'])
    if cuda: e0=torch.cuda.Event(enable_timing=True);e0.record()
    q=np.lexsort((Hd,R,To,Ly));cs=[(0,len(q))] if not look else [(a,b) for c in range(0,nl,LOOKL) for a,b in [np.searchsorted(Ly[q],(c,c+LOOKL)).tolist()] if b>a];E=[];EI=[];oks=[];ok2=[]
    for i in(q[s:min(s+C.ITEMS,b)] for a,b in cs for s in range(a,b,C.ITEMS)):
        n=len(i);u=Up();src=Read(u,fr[i],Ly[i],R[i],Hd[i],m);inv=np.empty(n,np.int64);inv[src.o]=np.arange(n);o=np.lexsort((Hd[i],R[i],Ly[i],To[i]));i=i[o];pm=inv[o];r,l,h,to=R[i],Ly[i],Hd[i],To[i]
        ur,uh,ulh,uw,up,uq=u.add(r),u.add(h),u.add(l*64+h),u.add(l*H+h),u.add(pm),u.add(span(pm*m,m));out=[]
        for a,b in runs(to): k=int(to[a]);w=int(wt[i[a]]);assert (wt[i[a:b]]==w).all();out.append((k,w,a,b,[(int(l[c]),c,d,u.add(c_at(k,l[c],r[c:d],h[c:d],w)),u.add(a_at(k,l[c],r[c:d],h[c:d],w)),u.add(q_at(r[c:d],h[c:d],m))) for c,d in((c+a,d+a) for c,d in runs(l[a:b]))]))
        pr=[(k,z) for k,_,_,_,y in out for z,*_ in y];up2=u.add(np.repeat(np.arange(len(pr)),[d-c for *_,y in out for _,c,d,*_ in y]));u.go(dev)
        if look: t1=now(cuda);see=before(C,S,P,X,np.unique(l).tolist(),eye,r,l,int(TT[eye])-1);tl+=now(cuda)-t1
        XA=src.go(C6,plain,P,u).index_select(0,u[up]);p=TT.index_select(0,u[ur]).long()-1;Q={x:src.queue(P,u,x).index_select(0,u[uq]) for x in QN};XB=[];new=[]
        for k,w,a,b,y in out:
            d=dither(C6.D,plain,u[ulh][a:b],p[a:b]) if w==2 else None;co,au=encode(C6,plain,X.M[k-2].stub,w,XA[a:b],T.w[k].index_select(0,u[uw][a:b]),d);new.append((co,au))
            if plain: p5.N['cuts']+=1
            for z,c,e,ic,ia,iq in y:
                D=P[k][1][z];D['codes'].view(-1,CB).index_copy_(0,u[ic],co[c-a:e-a].reshape(-1,CB));D['aux'].view(-1,AB).index_copy_(0,u[ia],au[c-a:e-a].reshape(-1,AB))
                for x in QN: (D[x].view(-1,KD) if D[x].dim()==4 else D[x].view(-1)).index_copy_(0,u[iq],Q[x][c*m:e*m])
            XB.append(values(C6,w,co,au,d))
        for v in([X.M[k-2].cs[z] for k,z in pr],[X.M[k-2].st[z] for k,z in pr]): s=torch.stack(v);s[u[up2],u[ur],u[uh]]=0;torch._foreach_copy_(v,list(s.unbind(0)))
        if look: t1=now(cuda);after_(C,S,P,X,see,out,new,fr[i],r,l,h,Gi[i],eye,int(TT[eye])-1,dev,oks,ok2);tl+=now(cuda)-t1
        E+=errors(XA,XB[0] if len(XB)==1 else torch.cat(XB));EI.append(i);N['pieces']+=1
    del XA,XB,Q,new
    # places, row modes (a store is on where it holds a head), and the matrices of the last layer as the next step's kernel must read them
    AT[Ly,R,Hd]=To;u=Up();ia,iw,il,ir,ih,it=(u.add(x) for x in(rows,A0,Ly,R,Hd,To));f=np.zeros((nk,nl,top),bool);t=f.copy();f[fr,Ly,R]=True;t[To,Ly,R]=True;k,l,x=np.nonzero(f|t);v=np.where((AT[l,x]==k[:,None]).any(1),2,-1);y=runs(k,l);pr=[(int(k[a]),int(l[a])) for a,_ in y]
    im,ix,iv,iy=u.add(np.repeat(np.arange(len(y)),[b-a for a,b in y])),u.add(x),u.add(v),u.add(f[k,l,x]);rr,hh=np.repeat(rows,H),np.tile(np.arange(H),len(rows));last=[]
    for a in range(0,len(rr),C.ITEMS): x,h=rr[a:a+C.ITEMS],hh[a:a+C.ITEMS];s=Read(u,AT[nl-1,x,h],np.full(len(x),nl-1),x,h);w=np.empty(len(x),np.int64);w[s.o]=np.arange(len(x));last.append((x,s,u.add(w)))
    u.go(dev);s=torch.stack(X.at);fl=[(s.index_select(1,u[ia])==u[iw].view(nl,len(rows),H)).all()];s[u[il],u[ir],u[ih]]=u[it].to(s.dtype);torch._foreach_copy_(list(X.at),list(s.unbind(0)))
    v=[P[k][1][l]['mode'] for k,l in pr];s=torch.stack(v);z=s[u[im],u[ix]];fl.append(((z==2)|((z==-1)&(u[iy]==0))).all());s[u[im],u[ix]]=u[iv].to(s.dtype);torch._foreach_copy_(v,list(s.unbind(0)))
    for x,s,w in last:
        O=s.go(C6,plain,P,u).index_select(0,u[w])
        for j in range(0,len(x),H): V2.U.pend[int(x[j])]=O[j:j+H]
    fl+=[~torch.stack(z).any() if z else fl[0] for z in(oks,ok2)]
    if cuda: e1=torch.cuda.Event(enable_timing=True);e1.record()
    t2=time.perf_counter();z=torch.cat([*E,torch.stack(fl).float()]).cpu().numpy();t3=time.perf_counter();N['waits']+=1;good=[bool(x) for x in z[-4:]]      # the one wait
    assert good[0],('X.at on the card is not the ledger X.arr',B.n,rows.tolist());assert good[1],('row modes',B.n,rows.tolist())
    er=np.empty(len(A),np.float32);er[np.concatenate(EI)]=z[:-4];n=nr[R];X.arr[To,R,Ly,Hd]=n;X.err[To,R,Ly,Hd]=er
    if look: a,b=good[2:];B.st['checked']+=1;N['looks']+=1;tally('state heads left alone at a conversion, and all other rows = before; the other stores not written, bytes',0,a);a or bad.append(('bytes of other heads moved',B.n,int(n[0])));tally('c365 one row of a cut also by the old encode: codes and scales the same, bytes',0,b);b or bad.append(('conversion is not the old one',eye,B.n))
    B.pend|=set(rows.tolist());res={};c=0
    for r,G in todo:
        o=res[r]=[]
        for q,w in G: o.append((tuple(sorted(q)),w,int(nr[r]),er[c:c+len(q)]));c+=len(q)
        X.n0+=len(G);B.st['groups']+=len(G)
    B.st['events']+=1;B.st['rows']+=len(todo);B.st['many']+=len(todo)>1;B.st['heads']+=len(A);N['events']+=1;N['heads']+=len(A);N['look']+=tl;N['launch']+=t2-t0-tl;N['wait']+=t3-t2;N['plan']+=time.perf_counter()-t3;N['most']=max(N['most'],time.perf_counter()-t0-tl) if N['events']>3 else 0.
    if cuda: N['card']+=e0.elapsed_time(e1)/1e3
    return res
def now(cuda):
    if cuda: torch.cuda.synchronize()
    return time.perf_counter()
# ---------------------------------------------------------------- the full check (cut365's), some events
def before(C,S,P,X,Ls,eye,r,l,t):
    return {z:([{n:S.raw(p[1][z][n]).clone() for n in('codes','aux',*S.QN)} for p in P],S.own_mat(P,eye,z,t) if ((r==eye)&(l==z)).any() else None) for z in Ls}
def after_(C,S,P,X,see,out,new,fr,r,l,h,gi,eye,t,dev,oks,ok2):
    """the copies made before, with what was to be written put in by cut346's own places, against the stores; row eye by the old encode"""
    L_=lambda x:torch.as_tensor(np.ascontiguousarray(x),dtype=torch.long).to(dev)
    for (k,w,a,b,y),(co,au) in zip(out,new):
        for z,c,e,*_ in y:
            old,XA0=see[z];view=lambda q,n:old[q][n].view(P[q][1][z][n].dtype);ci,ai,ps=C.C6.place(P,k,z,w,dev);ry,hy=L_(r[c:e]),L_(h[c:e]);j=ps[hy];view(k,'codes')[ry[:,None],ci[j]]=co[c-a:e-a];view(k,'aux')[ry[:,None],ai[j]]=au[c-a:e-a]
            for q in np.unique(fr[c:e]).tolist():
                v=c+np.nonzero(fr[c:e]==q)[0];rq,hq=L_(r[v]),L_(h[v])
                for n in S.QN: view(k,n)[rq,:,hq]=view(q,n)[rq,:,hq]
            v=c+np.nonzero(r[c:e]==eye)[0]
            if len(v): T_=X.M[k-2];c0,a0=S.encode(T_,XA0,z,t,dev);cj,aj=S.idx(P[k][0][z],h[v].tolist(),dev);D=P[k][1][z];ok2+=[(c0[cj]!=D['codes'][eye,cj]).any(),(S.raw(a0[aj])!=S.raw(D['aux'][eye,aj])).any()]
    for z,(old,_) in see.items(): oks+=[(a[n]!=S.raw(p[1][z][n])).any() for a,p in zip(old,P) for n in a]
# ---------------------------------------------------------------- switch
def after(m):
    """right after cut365 is imported"""
    s=hashlib.md5(inspect.getsource(m.cut).encode()).hexdigest();assert s==SHA,('cut381: cut365.cut has changed',s);m._cut365=m.cut;m.cut=cut;DONE.append(m.__name__);atexit.register(report);print(f'[cut381] cut365: state cuts of a step in one pass over all layers; full check at the first {FIRST} events and every {EVERY}th',flush=True)
def report():
    n=N;e=max(n['events'],1);q=max(n['looks'],1);ms=lambda k:f"{n[k]/e*1e3:.1f}"
    print(f"[cut381] end: changed {DONE}; events {n['events']}, heads {n['heads']}, pieces {n['pieces']}, uploads {n['uploads']}, waits for the card {n['waits']}, fits {n['fits']} (asked the card for the width {n['fits_asked']}); ms an event: host until all is launched {ms('launch')}, wait at the end {ms('wait')}, books {ms('plan')}, slowest after the 3rd {n['most']*1e3:.1f}; card from first to last launch {ms('card')}; full checks {n['looks']}, {n['look']/q*1e3:.1f} ms each",flush=True)
