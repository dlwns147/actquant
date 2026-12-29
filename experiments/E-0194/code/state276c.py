"""state276c.py (step 276c) = state276.py (imported, not edited) and nothing kept that no launch reads. refill276c.py calls adapt(text). Same arithmetic, same bytes stored, same checks; four things are gone, in EVERY arm where it has them
WHY  276 at 100 texts, N4 .50: X peaks .71 GiB over PM-KVQ, its pool + queues only 62 MiB. MiB by the code (mem276.py measures them):                                                          X     N
  1 index tensors (pre126._PL): place of every code and scale of every head as int64, 8 B a stored byte, one set a store; X had them for six stores before the slice                              330   102
    -> plan(): start places are kept (some KB), the long tensors are made for the one layer in use and die with the call. Same dtype, same order, so every reader is as before
  2 C.BUF['Y'] [slots, 32, 128, 128] FP32: matrix the last layer's kernel decoded, read only by the check after a conversion (two139u, joint149)                                                   200    -
    -> the same memory as ss.SS. SS is N's working matrix of a write; the fused kernels of X never get it (state183.go), the model gets it back as "the state" and copies it nowhere (InplaceDict: same address)
  3 ss.SO, as large: only for the unfused torch path state98f._decode_op, which no arm here runs -> not made; that path would stop at None                                                      200   200
  4 check of slot 0 at every KV lowering (pkv179k.lowers): ALL KV of the text as BF16 before and after, 8 MiB a block of 128 tokens. X lowers up to block 33, N up to about 17                  264   136
    -> the copies lie on the host; same check
STAYS in X alone  scratch of the fused kernels 17.2 (state183.SC: row / column scales and queue products of 100 x 32 heads, live inside a layer's launches), workspace of a cut about 50, only while it runs
E276=0: the present engine, nothing of this. MEM276=1: account by owner (mem276.py)"""
import inspect,os,torch
import state276 as Z, pkv179k as PK
REC={};HOLD=[];AR={}
def __getattr__(n): return getattr(Z,n)
def ar(n,dev):
    k=str(dev)
    if k not in AR or AR[k].numel()<n: AR[k]=torch.arange(max(n,16384),device=dev)
    return AR[k][:n][None]
def rec(L,dev,cols=None):
    """{width: (heads, first code byte, bytes a head, [(first scale, how many) ..])} in the order of pre126._plan; cols: the column scales have a place of their own"""
    g={}
    for h,(b,co,ao,nb,na) in enumerate(L.heads): g.setdefault(b,[]).append((h,co,ao,nb,na))
    o={};t=lambda x:torch.tensor(x,device=dev)
    for b,v in g.items(): nb,na=v[0][3:];assert all(x[3:]==(nb,na) for x in v);o[b]=(t([x[0] for x in v]),t([x[1] for x in v]),nb,[(t([x[2] for x in v]),na)] if cols is None else [(t([x[2] for x in v]),na-128),(t([cols[x[0]] for x in v]),128)])
    REC[id(L),str(dev)]=o;HOLD.append(L);return o      # HOLD: the key is an address
def plan(L,dev):
    """in place of pre126._plan: the same tensors, made anew"""
    q=REC.get((id(L),str(dev))) or rec(L,dev);return {b:(hs,co[:,None]+ar(nb,dev) if nb else None,torch.cat([a[:,None]+ar(n,dev) for a,n in p],1) if len(p)>1 else p[0][0][:,None]+ar(p[0][1],dev)) for b,(hs,co,nb,p) in q.items()}
def lay6(L,dev):
    """state276.lay6 without the long tensors"""
    M=[];H=[];C=[];KP,CB,LB,FR=Z.KEEP,Z.CB,Z.LB,Z.FR
    for h,(b,_,_,nb,na) in enumerate(L.heads):
        assert b in KP and nb==2048*b and na==(640 if b==2 else 256);s=(CB+512*h)//2;co=16384*h;ao=(co+FR)//2 if b==2 else s;col=s+128;n=512 if b==2 else 128;M.append([b,co,ao,col-n]);H.append((b,co,ao,nb,na));C.append(col)
    L.heads=H;L.NB,L.NA=LB,LB//2;L.meta=torch.tensor(M,dtype=torch.int32,device=dev);rec(L,dev,C);Z.T.layers.append(L)
def scratch(s,H):
    """engine98i._fs_scratch without SO; X: C.BUF['Y'] lies here too"""
    P,SF=Z.G['P'],Z.G['SF']
    if getattr(s,'SSf',None) is None:
        s.SSf=torch.zeros(P.MF,H,SF.KD,SF.VD,device=s.dev)
        if Z.T.joint: S=Z.G['S158'];assert S.step159 is S.step183 and not S.C.KEEP_T and 'Y' not in S.C.BUF,'only for the fused kernels: they alone never write SS';S.C.BUF['Y']=s.SSf
    m=getattr(s.cur,'m',P.MF) if s.cur is not None else P.MF;s.SS,s.SO=s.SSf[:m],None;return s.SS
def bind(g):
    Z.bind(g)
    if not Z.ON: return
    PR=Z.G['PR'];assert not PR._PL,'a layout was used before the driver';PR._plan=plan;Z.lay6=lay6;Z.G['SF'].FastStore._scratch=scratch
    s=inspect.getsource(PK.lowers);a,b='al=lambda:{(i,o):st.pages(o,i,r,0,n) for','al=lambda:{(i,o):st.pages(o,i,r,0,n).cpu() for';assert s.count(a)==1,'pkv179k.lowers has changed';exec(compile(s.replace(a,b),PK.__file__+' lowers, copies on the host','exec'),PK.__dict__)
    if os.environ.get('MEM276')=='1': import mem276;mem276.bind(Z,g)
def finish(out):
    Z.finish(out)
    if not Z.ON: return
    ss=Z.T.eng.state_store;assert not Z.G['PR']._PL and ss.SO is None and ss.SSf is not None;m=2**20;Y=Z.G['S158'].C.BUF.get('Y') if Z.T.joint else None;assert not Z.T.joint or Y.data_ptr()==ss.SSf.data_ptr()
    print(f'[state276] 276c: no index tensors kept ({len(REC)} layouts, {sum(x.numel()*8 for o in REC.values() for q in o.values() for x in (q[0],q[1],*(a for a,_ in q[3])))/m:.2f} MiB of start places), no SO, one step matrix of {ss.SSf.numel()*4/m:.1f} MiB'+(', the decoded matrix of the last layer in it' if Y is not None else '')+', copies of the KV check on the host',flush=True)
    if os.environ.get('MEM276')=='1': import mem276;mem276.finish(out)
def adapt(s):
    s=Z.adapt(s);a='import state276 as Z6;';assert s.count(a)==1;return s.replace(a,'import state276c as Z6;')
