"""state285.py (step 285): state207.py (executed here, not edited; K = 8 for every head) where a head's place is (store = width, r = key rows kept). Imported by joint285.py only; its writes need kern285.py (go285.py)
  X.kr[layer]   int32 [rows, H], read by the kernels: key rows kept, 128 at a text's start. X.rk[layer] int16 [H, 128] = rk285.npz; key coordinate = first axis of a head's matrix, head = 32 * layer + h
  convert       a group (heads, (w, [r a head])) after a step.
                1  rows that go: in the store the head lives in, the FP16 scales of the dropped rows and the dropped keys of the 8 FP8 queue entries are set to 0. This IS 'decode, zero the dropped rows' without a rounding: the kept rows decode to the bytes' old values
                2  the width falls: state207.convert, the one arm X uses (decode from the store, ONE encode by the new store's encoder, queue copied); then the dropped rows' scales are set to 0 in the new store too, since the encoder gives an empty row the smallest scale, and 2 bit has no level 0
                w unchanged: step 1 alone. An encode at the same width would round the kept rows a second time for nothing; the scales are fitted anew at the next write in either case
  the bytes     the engine stores full heads; what a head is charged is the ledger's (joint285.py)
CHECKS state207's; at a cut of rows only the dropped rows' scales and queue keys of that row and those heads change (chk); rows dropped earlier are still 0 before each cut; ok(): r = the ledger's, scales and queue of dropped rows 0; probe(): the same after EVERY step, and the decoded matrices (dropped max abs, all finite) after a cut and every 16 steps
OUT.s285.npz: steps [n, 5] (row, token, head, width, r), chk = counts and largest values of these checks"""
import os
_f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'state207.py');exec(compile(open(_f).read(),_f,'exec'),globals())
_a7,_c7,_o7=alloc,convert,ok;HERE285=os.path.dirname(os.path.abspath(__file__))
class Z5: idx={};n=dict(cuts=0,row_cuts=0,tests=0,decodes=0);mx=dict(scale=0.,decoded=0.,back=0.);bad=0;cut=set()
def alloc(ss,n):
    _a7(ss,n);assert (X.k0==8).all(),'queue lengths other than 8 are not part of this step';k=np.load(os.path.join(HERE285,'rk285.npz'))['rk'];assert k.dtype==np.int16 and k.shape==(24,32,128) and (np.sort(k,-1)==np.arange(128)).all()
    X.rk=[torch.tensor(k[q],device=ss.dev).contiguous() for q in range(24)];X.kr=[torch.full((n,32),128,dtype=torch.int32,device=ss.dev) for _ in range(24)];Z5.idx={}
def scales(k,j,L,dev):
    """[H, 128, g]: places of the row scales of every head in a row's aux (g = 4 at 2 bit, else 1); stores of one width"""
    if (k,j) not in Z5.idx:
        g={(na-128)//128 for *_,na in L.heads};assert len(g)==1 and g<={1,4},('a store of one width',k,j);g=g.pop();Z5.idx[k,j]=(torch.tensor([ao for _,_,ao,_,_ in L.heads],device=dev)[:,None,None]+torch.arange(128,device=dev)[:,None]*g+torch.arange(g,device=dev))
    return Z5.idx[k,j]
def left(P,r,j,kr=None):
    """what is stored for dropped rows of layer j: largest scale, number of queue bytes that are not 0"""
    dr=X.rk[j]>=(X.kr[j][r] if kr is None else kr)[:,None];m=torch.zeros((),device=dr.device);q=torch.zeros((),dtype=torch.long,device=dr.device)
    for k in sorted(set(X.at[j][r][dr.any(1)].tolist())):
        d=P[k][1][j];w=dr&(X.at[j][r]==k)[:,None];m=torch.maximum(m,(d['aux'][r][scales(k,j,P[k][0][j],dr.device)].abs().amax(-1).float()*w).amax());q=q+(((raw(d['qp'][r]).view(8,32,128)&127)!=0)&w[None]).sum()      # & 127: a masked key of a negative k is stored as -0
    return m,q
def drop(P,r,j,hs):
    """dropped rows of heads hs, where each head lives: scale 0, queue keys 0"""
    a=X.at[j][r];at=a.tolist();w=torch.zeros_like(X.rk[j],dtype=torch.bool);w[hs]=(X.rk[j]>=X.kr[j][r][:,None])[hs]
    for k in sorted({at[h] for h in hs}): d=P[k][1][j];m=w&(a==k)[:,None];d['aux'][r,scales(k,j,P[k][0][j],m.device)[m].reshape(-1)]=0;d['qp'][r].masked_fill_(m[None],0)
@torch.no_grad()
def convert(eng,sl,r,g,n,chk=False,tally=None,bad=None):
    """g = (heads, (width, [rows a head])) -> relative squared change of each head's matrix, dropped rows and new rounding together"""
    heads,(w,Rn)=g;Rn=dict(zip(heads,map(int,Rn)));P=stores(sl.state['S']);dev=X.kr[0].device;t=int(d170.TT[r])-1;last=len(W.L)-1;to=0 if w==8 else 2+X.wid.index(w);by={};A={};fall=[]
    if r not in W.sw: W.sw[r]=dict(t=len(sl.items[r]['_gen']),w0=BN.S.writes.get(r,0),E=None,rid=sl.items[r]['x']['rid'])
    for x in sorted(heads): by.setdefault(x//32,[]).append(x%32)
    for j,hs in by.items():
        r0=X.kr[j][r].clone();r1=r0.clone();r1[hs]=torch.tensor([Rn[32*j+h] for h in hs],dtype=r1.dtype,device=dev);at=X.at[j][r].tolist();same=[at[h]==to for h in hs];lo,hi=r1.tolist(),r0.tolist();fall+=[32*j+h for h in hs if at[h]!=to]
        assert bool((r1<=r0).all()) and all(not s or lo[h]<hi[h] for s,h in zip(same,hs)) and all(int(P[k][1][j]['mode'][r])==2 for k in {at[h] for h in hs}),('a head goes down only, in width, in rows or both',r,j,hs)
        A[j]=own_mat(P,r,j,t);o=(X.rk[j]>=r0[:,None])[...,None];Z5.mx['back']=max(Z5.mx['back'],float((A[j]*o).abs().amax()))
        if chk: old=[{q:e[j][q].clone() for q in('codes','aux',*QN)} for _,e in P]
        X.kr[j][r]=r1;c=[h for h in hs if lo[h]<hi[h]];c and drop(P,r,j,c);Z5.n['cuts']+=len(hs);Z5.n['row_cuts']+=len(c)
        if chk:
            new=(X.rk[j]>=r1[:,None])&(X.rk[j]<r0[:,None]);k_=True
            for k,(L,e) in enumerate(P):
                for q in old[k]:
                    m=raw(old[k][q])!=raw(e[j][q])
                    if q=='qp': m&=((raw(old[k][q])|raw(e[j][q]))&127)!=0      # -0 (a masked negative key, 0x80) set to 0 at a later cut is no change of value
                    if q in('codes','qps','qv','qvs') or k==1: k_&=not bool(m.any());continue
                    v=torch.zeros_like(old[k][q],dtype=torch.bool);s=(new&(X.at[j][r]==k)[:,None])
                    if q=='aux': v[r,scales(k,j,L[j],dev)[s].reshape(-1)]=True
                    else: v[r]=s[None].expand_as(v[r])
                    k_&=not bool((m.view(*v.shape,-1).any(-1)&~v).any())
            tally('cut of key rows: nothing but the dropped rows of these heads written, bytes',0,k_);k_ or bad.append(('a cut of rows wrote elsewhere',r,j,n))
    u=len(X.kp)
    if fall:
        _c7(eng,sl,r,(fall,(w,[8]*len(fall))),n,chk,tally,bad);del X.kp[u:]
        f=set(fall)
        for j,hs in by.items(): c=[h for h in hs if 32*j+h in f];c and drop(P,r,j,c)
    else: X.n0+=1
    X.kp+=[(r,n,x,w,Rn[x]) for x in sorted(heads)];E=[]
    for j,hs in by.items(): B=own_mat(P,r,j,t);E.append(((B-A[j]).square().sum((1,2))/A[j].square().sum((1,2)).clamp_min(1e-30))[hs].cpu().numpy())
    V2.U.pend[r]=own_mat(P,r,last,t,True);Z5.cut.add(r);return np.concatenate(E)      # two139u holds the kernel's decode of the next step against it
def ok(sl,r,at):
    """at = store + 16 r of every head by the ledger"""
    at=np.asarray(at)
    if not _o7(sl,r,at%16+16*8): return False
    P=stores(sl.state['S'])
    return all((X.kr[j][r].cpu().numpy()==at[j]//16).all() and not any(bool(v) for v in left(P,r,j)) for j in range(24))
@torch.no_grad()
def probe(sl,live):
    """after a step (smoke): dropped rows hold nothing; now and then the matrices themselves"""
    P=stores(sl.state['S'])
    for r in live:
        J_=[j for j in range(24) if bool((X.kr[j][r]<128).any())]
        if not J_: Z5.cut.discard(r);continue
        z=[left(P,r,j) for j in J_];m=float(torch.stack([a for a,_ in z]).amax());q=int(torch.stack([b for _,b in z]).sum());Z5.n['tests']+=1;Z5.mx['scale']=max(Z5.mx['scale'],m);Z5.bad+=q>0
        if r in Z5.cut or len(sl.items[r]['_gen'])%16==0:
            Z5.cut.discard(r);Z5.n['decodes']+=1;t=int(d170.TT[r])-1
            for j in J_: M=own_mat(P,r,j,t);Z5.bad+=not bool(torch.isfinite(M).all());Z5.mx['decoded']=max(Z5.mx['decoded'],float((M*(X.rk[j]>=X.kr[j][r][:,None])[...,None]).abs().amax()))
def finish(out,p,la,want,path,rwant):
    """rwant {row: [(token, head, width, r)]} by the ledger; the rest: state159b.finish on the changes of store"""
    bad=_finish(out,p,la,want,path);q=sorted(X.kp);w=sorted((r,n,h,b,k) for r,v in rwant.items() for n,h,b,k in v)
    if q!=w: bad.append(('steps of (bits, key rows) are not the table',[a for a in q if a not in w][:3],[a for a in w if a not in q][:3]))
    if Z5.bad or any(Z5.mx.values()): bad.append(('dropped rows hold something, or a value is not finite',Z5.bad,Z5.mx))
    a=np.array(q,int).reshape(-1,5);print(f'[s285] {len(a)} steps of heads over (bits, key rows) = the table: {q==w}; by rows kept {({int(k):int((a[:,4]==k).sum()) for k in np.unique(a[:,4])[::-1]})}; {Z5.n}, largest value found in dropped rows {Z5.mx}, failures {Z5.bad}',flush=True)
    np.savez_compressed(out+'.s285.npz',steps=a,chk_names=[*Z5.n,*Z5.mx,'bad'],chk=[*map(float,Z5.n.values()),*Z5.mx.values(),float(Z5.bad)]);return bad
