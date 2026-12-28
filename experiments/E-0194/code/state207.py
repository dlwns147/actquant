"""state207.py (step 207, arm V): state179.py (executed here, not edited) where a head's place is the pair (store = width, K), K = length of its FP8 queue. Imported by joint207.py only; its writes need kern207.py (go207.py)
  X.kq[layer]   int32 [rows, H], read by the kernels: K of the head in the store it lives in. X.k0 [768] = K at 8 bit, every row's start (head 'k0' of the spec); a new text in a slot starts there with an empty queue (refill207.py)
  X.cq[store, layer]  [9, H, 3] constants a, b, c of a write by K: row 8 = arm X's (U{w}z), rows 0, 2, 4 = V207_cmp.npz (law207.py), NaN where there is none
  queue         slots filled from the right, see kern207.py: slots below 8 - K and slots not filled have scale 0
  convert       a group (heads, (w, [K of each])) after a step: one encode a layer and width, as in X, whatever the K. Matrix = decoded from the head's store + the queue entries the new K has no room for, oldest first; ONE encode by the store's own encoder (ls126._write, phase TT - 1), exactly the one arm X's conversion does. The other entries are copied. K that grows: no entry changes, the new slots are empty
                w unchanged: the same store; without an entry to write out (all empty, or K grows) the codes are not touched. K = 8 on both sides: state159b.convert, step for step
CHECKS as state159b.convert (other heads, rows, stores untouched; the codes do not depend on the other heads), + ok(): K of every head = the ledger's, slots below 8 - K empty. OUT.s207.npz: kpath [n, 6] (row, token, head, width, K, entries written out), kend [row, layer, head], evicted"""
import os
_f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'state179.py');exec(compile(open(_f).read(),'state207(state179.py)','exec'),globals())
_alloc,_ok,_finish=alloc,ok,finish;CF='V207'
def constants(name=CF):
    """[store, layers, 9, H, 3], a = 0"""
    P=[(8,C.CO),(None,None),*((m.wid,np.stack([m.co[q].cpu().numpy() for q in sorted(m.co)])) for m in X.M)];o=np.full((len(P),24,9,32,3),np.nan,np.float32);o[1]=0
    try: Z=np.load(C.coef_path(name))
    except FileNotFoundError: Z=None
    for i,(w,co) in enumerate(P):
        if w is None: continue
        o[i,:,8]=co
        if Z is None: continue
        W_,K_=Z['W'].tolist(),Z['K'].tolist();assert float(Z['kap'])==C.KAP and float(Z['tau'])==C.TAU,'other bounds';z=np.stack([0*Z['bh'],Z['bh'],Z['ch']],-1)[W_.index(w)]      # [K, 24, 32, 3]
        assert np.array_equal(z[K_.index(8)].astype(np.float32),o[i,:,8]),('K = 8 is not arm X\'s',w)
        for k,n in enumerate(K_): o[i,:,n]=z[k]
    return o
def alloc(ss,n):
    _alloc(ss,n);dev=ss.dev;k=torch.tensor(np.asarray(X.k0).reshape(24,32),dtype=torch.int32,device=dev);assert set(np.unique(X.k0).tolist())<={0,2,4,8};X.kq=[k[q][None].repeat(n,1).contiguous() for q in range(24)];X.kp=[];X.ev=0
    assert W.L[0].H==32 and len(W.L)==24;X.cn=constants();X.cq={(i,q):torch.tensor(X.cn[i,q],device=dev).contiguous() for i in range(len(X.cn)) for q in range(24)}
def starts(k0): X.k0=np.asarray(k0,int)
def served(pairs):
    """constants there for every (head, width, K) the tables use"""
    for h,w,K_ in pairs: i=0 if w==8 else 2+X.wid.index(w);assert np.isfinite(X.cn[i,h//32,K_,h%32]).all(),('no write constants for',h,w,'bit, K',K_,'(law207.py)')
@torch.no_grad()
def convert(eng,sl,r,g,n,chk=False,tally=None,bad=None):
    """g = (heads, (width, [K a head])) -> relative squared error of the encodes (heads whose codes were not touched: 0)"""
    heads,(w,Kn)=g;Kn=dict(zip(heads,Kn));to=0 if w==8 else 2+X.wid.index(w);ss,st=eng.state_store,sl.state['S'];t=int(d170.TT[r])-1;by={};E=[];last=len(W.L)-1;P=stores(st);T=None if to==0 else X.M[to-2];B,D=P[to];S0=types.SimpleNamespace(L=B,stub=ss) if T is None else T      # stub: what ls126._write reads the widths and weights of
    for x in sorted(heads): by.setdefault(x//32,[]).append(x%32)
    if r not in W.sw: W.sw[r]=dict(t=len(sl.items[r]['_gen']),w0=BN.S.writes.get(r,0),E=None,rid=sl.items[r]['x']['rid'])
    W8=lambda k,j,h:P[k][0][j].bits[h]
    for j,hs in by.items():
        i=torch.tensor(hs,device=ss.dev);fr=X.at[j][r,i].tolist();K0=X.kq[j][r,i].tolist();K1=[Kn[32*j+h] for h in hs];b=D[j]
        assert all(k!=1 and (W8(to,j,h)<W8(k,j,h) or k==to and u<q) for k,h,q,u in zip(fr,hs,K0,K1)) and (to==0 or X.use[to-2][j,hs].all()),('a head goes down only: fewer bits, or as many with a shorter queue',r,j,hs,fr,K0,to,K1)
        assert all(int(P[k][1][j]['mode'][r])==2 for k in fr) and int(b['mode'][r]) in(-1,2)
        s=slice(None) if chk else slice(r,r+1);k0=r if chk else 0;old=[{q:raw(e[j][q][s]).clone() for q in('codes','aux',*QN)} for _,e in P]
        XA=own_mat(P,r,j,t);dq=lambda c,z:c.contiguous().view(torch.float8_e4m3fn).float()*z[...,None];wr=torch.zeros(32,dtype=torch.bool,device=ss.dev);nx=0      # wr: heads whose codes are written
        low=torch.arange(8,device=ss.dev)[:,None]<8-torch.tensor(K1,device=ss.dev)[None]      # [slot, head of hs]: no room for it any more
        for k in sorted(set(fr)):
            z=[z for z,a in enumerate(fr) if a==k];ik=i[z];d=P[k][1][j];f=low[:,z]&(d['qps'][r][:,ik]!=0)&(d['qvs'][r][:,ik]!=0);wr[ik]=f.any(0)|(k!=to);nx+=int(f.sum())
            if bool(f.any()):
                p_,v_=dq(d['qp'][r][:,ik],d['qps'][r][:,ik]*f),dq(d['qv'][r][:,ik],d['qvs'][r][:,ik]*f)
                for m in range(8): XA[ik]=XA[ik]+p_[m][:,:,None]*v_[m][:,None]      # oldest first; an entry that stays adds 0
        hw=[h for h in hs if bool(wr[h])]
        if hw:
            co,au=encode(S0,XA,j,t,ss.dev);ci,ai=idx(B[j],hw,ss.dev)
            if chk: Z=torch.zeros_like(XA);Z[hw]=XA[hw];c2,a2=encode(S0,Z,j,t,ss.dev);ok=torch.equal(c2[ci],co[ci]) and torch.equal(raw(a2[ai]),raw(au[ai]));tally('state head: codes = those of the whole conversion, whatever the other heads hold, bytes',0,ok);ok or bad.append(('conversion depends on other heads',r,j))
            b['codes'][r,ci]=co[ci];b['aux'][r,ai]=au[ai];p=old[to];v=p['aux'].view(torch.float16);p['codes'][k0,ci]=co[ci];v[k0,ai]=au[ai]
        for k in sorted(set(fr)):      # queue: from the head's own store, what leaves it now is empty
            z=[z for z,a in enumerate(fr) if a==k];ik=i[z]
            for q in QN:
                y=P[k][1][j][q][r][:,ik].clone()
                if q in('qps','qvs'): y[low[:,z]]=0
                b[q][r][:,ik]=y;old[to][q].view(b[q].dtype)[k0][:,ik]=y
        mv=[h for h,k in zip(hs,fr) if k!=to]
        if mv: T.cs[j][r,mv]=0;T.st[j][r,mv]=0
        ok=all(torch.equal(a[q],raw(e[j][q][s])) for a,(_,e) in zip(old,P) for q in a)
        if tally: tally('state heads left alone at a conversion, and all other rows = before; the other stores not written, bytes',0,ok)
        ok or bad.append(('bytes of other heads moved',r,j,n))
        X.at[j][r,i]=to;X.kq[j][r,i]=torch.tensor(K1,dtype=torch.int32,device=ss.dev);b['mode'][r]=2;X.arr[to,r,j,mv]=n;X.ev+=nx
        for k in set(fr):
            if not bool((X.at[j][r]==k).any()): P[k][1][j]['mode'][r]=-1
        XB=SW.mat(B[j],b,r,j,t);e=((XB-XA).square().sum((1,2))/XA.square().sum((1,2)).clamp_min(1e-30));e=torch.where(wr,e,torch.zeros_like(e)).cpu().numpy();X.err[to,r,j,mv]=e[mv];E.append(e[hs])
        X.kp+=[(r,n,32*j+h,w,q) for h,q in zip(hs,K1)]
    V2.U.pend[r]=own_mat(P,r,last,t,True);X.n0+=1;return np.concatenate(E)
def ok(sl,r,at):
    """at = store + 16 K of every head by the ledger"""
    at=np.asarray(at)
    if not _ok(sl,r,at%16): return False
    P=stores(sl.state['S'])
    for j in range(24):
        k=X.kq[j][r];h=X.at[j][r]
        if not (k.cpu().numpy()==at[j]//16).all(): return False
        low=torch.arange(8,device=k.device)[:,None]<8-k[None]
        for s,(_,e) in enumerate(P):
            if bool(((e[j]['qps'][r]!=0)|(e[j]['qvs'][r]!=0))[low&(h==s)[None]].any()): return False
    return True
def finish(out,p,la,want,path,kwant):
    """kwant {row: [(token, head, width, K)]} by the ledger; the rest: state159b.finish on the changes of store"""
    bad=_finish(out,p,la,want,path);q=sorted(X.kp);w=sorted((r,n,h,b,k) for r,v in kwant.items() for n,h,b,k in v)
    if q!=w: bad.append(('steps of (bits, K) are not the table',[a for a in q if a not in w][:3],[a for a in w if a not in q][:3]))
    a=np.array(q,int).reshape(-1,5);print(f'[s207] {len(a)} steps of heads over (bits, K) = the table: {q==w}; steps to K 0 / 2 / 4 / 8: {[int((a[:,4]==k).sum()) for k in(0,2,4,8)]}; queue entries written out at steps {X.ev}; heads that start at 8 bit with K 0 / 2 / 4 / 8: {[int((X.k0==k).sum()) for k in(0,2,4,8)]}',flush=True)
    np.savez_compressed(out+'.s207.npz',steps=a,k0=X.k0,evicted=X.ev);return bad
