"""state413.py (step 413) = state276d.py (imported, not edited: state and KV in one pool) under the drivers joint371 (arm Og) and joint214 (arm H). refill413.py calls adapt(text). Why: notes413.md
 1 noloss   state276.lossmap answers (0., None); hook365.on asks m.F.any() of it: a zero tensor instead
 2 grouped  cut365.cut (the cuts of a step together) in the pool, two places of its text changed in memory: (a) the full check holds ONE copy of the region for all stores (they are the same bytes here),
            (b) after a layer's writes st.cut() gives the head's freed pages to the free lists. cut381 is not used (it takes a head's scales as one run of bytes; in the pool the 2-bit column scales lie apart). E346_OLD=1: cuts one by one (state276.convert), no patch
 3 counters the largest sum over the rows of a step of their ledger bytes; the torch peak; the workspace of a grouped cut
ENV as state276d.py (E276=0: the present engine, only the counters and the tap)"""
import inspect,os,sys,numpy as np,torch
import state276 as Z, state276d as D, pkv179k as PK
G=dict(led=(0,0),ws=0,ev=0,heads=0,on=False,g=None)
def __getattr__(n): return getattr(D,n)
def adapt(s):
    s=Z.adapt(s);a='import state276 as Z6;';assert s.count(a)==1;return s.replace(a,'import state413 as Z6;')
def noloss(L,x,dev): assert not np.any(x),'a loss of its own in a middle store is not kept here';return torch.zeros((),device=dev),None
# ---------------------------------------------------------------- grouped cuts in the pool
def pool_old(S,Ds,QN):
    """in place of cut365's copy a store: all stores are the same tensors, codes and aux the same bytes -> one copy, every store's view of it"""
    d=Ds[0];assert all(e[n].data_ptr()==d[n].data_ptr() for e in Ds for n in('codes','aux',*QN)) and d['aux'].data_ptr()==d['codes'].data_ptr(),'stores of the pool are not one region'
    o={n:S.raw(d[n]).clone() for n in('codes',*QN)};o['aux']=o['codes'];return [o]*len(Ds)
def pool_cut(l,q,R,Hd,To,bits):
    """the heads just written: what lies behind their new width goes to the free lists (state276.convert does this one by one)"""
    st=Z.T.st
    for i in q.tolist():
        r,h=int(R[i]),int(Hd[i]);w=int(bits[int(To[i]),l,h]);assert int(st.hw[r,Z.HH*l+h])>w,('a head goes down only',r,l,h,w);st.cut(r,l,h,w);G['heads']+=1
SUBS=(("old=[{n:S.raw(e[n]).clone() for n in('codes','aux',*QN)} for e in D]","old=pool_old(S,D,QN)"),
      ("        for k in range(nk):      # a store is on where it holds a head\n","        pool_cut(l,q,R,Hd,To,bits)\n        for k in range(nk):      # a store is on where it holds a head\n"))
def grouped():
    import cut365 as C
    if getattr(C,'pooled413',False): return
    u=inspect.unwrap(C.cut).__code__.co_filename;assert u.endswith('cut365.py'),('cut365.cut is already another one (cut381 on PYTHONPATH?)',u)
    s=inspect.getsource(C.cut)
    for a,b in SUBS: assert s.count(a)==1,('state413: cut365.cut has changed',s.count(a),a[:80]);s=s.replace(a,b)
    C.pool_old,C.pool_cut=pool_old,pool_cut;exec(compile(s,'<state413 cut365.cut in the pool>','exec'),C.__dict__);f=C.cut;G['on']=True
    def cut(*a):
        Z.T.pk=max(Z.T.pk,Z._mx());torch.cuda.reset_peak_memory_stats();base=torch.cuda.memory_allocated();o=f(*a);G['ws']=max(G['ws'],Z._mx()-base);G['ev']+=1;return o
    C.cut=cut;C.pooled413=True;print('[state413] cuts of a step together, in the pool (cut365.cut with one check copy and the freed pages given back)',flush=True)
# ---------------------------------------------------------------- into the driver (state276.REP: bind, make, same, finish)
def bind(g):
    d=sys.modules.get('d371');assert d is None or 'launches' not in d.KEEP,'d371 switched the kernels before the pool did: kern276 would not be the plain codec'
    D.bind(g);G['g']=g
    if Z.ON and Z.T.joint: Z.G['S158'].lossmap=noloss
    f=PK.leave
    def leave(s,sl):
        f(s,sl);v=[L.now() for r,L in G['g']['J'].led.items() if sl.items[r] is not None];t=int(sum(v))
        if t>G['led'][0]: G['led']=(t,len(v))
    PK.leave=leave
def make(g,eng,rows):
    st=D.make(g,eng,rows)
    if Z.ON and Z.T.joint and os.environ.get('E346_OLD')!='1': grouped()
    return st
def finish(out):
    D.finish(out);b,n=G['led'];p=torch.cuda.max_memory_allocated()
    how='as the present engine makes them' if not Z.ON else 'none (fixed state)' if not Z.T.joint else f"grouped: {G['ev']} events, {G['heads']} heads given back, largest workspace {G['ws']/2**20:.1f} MiB, pieces of {os.environ.get('E346_ITEMS','1024')} heads" if G['on'] else f'one by one: {Z.T.ncut} cuts'
    if G['on']: assert G['ev']>0 and G['heads']>0,'the grouped cuts of the pool never ran'
    print(f'[state413] ledger: largest sum of the rows\' ledgers at one step {b} B = {b/2**30:.3f} GiB ({n} rows) | torch peak from the decode slice on {p/2**30:.3f} GiB | state cuts {how}',flush=True)
