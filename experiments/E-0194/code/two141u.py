# two141u.py: WRITTEN BY build141.py = two139u.py, unchanged
"""two139u.py: step 139 (c), the state in two coded stages; used by joint139u.py (KV code of steps 132, 139 a) and joint139us.py (signed 2-bit KV code of step 115).
Engine plan (E168_PLAN, E191_CMP) = first stage U8 + U8u: 8 bit in all 768 heads, FP8 queue of the last 8 writes, RSR, compensation, prompt pieces rounded by the same codec. Second store (sw194.py: own codes, scales, queue, mode, constants;
allocated before the graph is captured) = the end plan (E194_PLANB, E194_CMPB). Every layer step = the end plan's launches on the second store, then the deployed step on the first; a row is active in exactly one of them.
  LzU  row runs in the first store; at the conversion sw194.to_b decodes ITS STORED 8-BIT CODES (no exact copy exists in the run), encodes them once in the end plan's widths at the same phase, copies the queue byte for byte, and the row goes on in the second store
  LzO  row under the end plan from the first prompt token: prompt pieces and join with the end plan, then only the second store
No kernel is new: launches are those of sw194.py (step 61), which are those of cmp191.py."""
import os,json,numpy as np,torch
import replay104 as R
SW=R.SWM;W=SW.W;C,BN,BR,d170=R.C,R.BN,R.BR,R.d170
nbytes=lambda lay:sum(int(b)*2048+256+(1024 if int(b)==2 else 256) for q in range(24) for b in lay[q].bits)+8*264*768+96      # = the 6,997,856 B of HX1017: codes, FP16 scales; 8 queue entries of 264 B a head; 96 B of counters
class U: lz=[];pend={};first=[0,0]
def okmode(sl,r,x):
    """row r is active in the first (x) or in the second store, in every layer"""
    a,b=(2,-1) if x else (-1,2);return all(int(d['mode'][r])==a and int(W.d[j]['mode'][r])==b for j,d in sl.state['S'].items())
def own(stA,r,sl):
    for j,d in stA.items(): W.cs[j][r]=0;W.st[j][r]=0;d['mode'][r]=-1;W.d[j]['mode'][r]=2
    W.cnt[r]=0;W.sw[r]=dict(t=len(sl.items[r]['_gen']),w0=0,E=None,rid=sl.items[r]['x']['rid'])
def convert(eng,sl,r,ap):
    """called after a step: the count is the one the next step decodes with"""
    ap(eng,sl,[(r,['toB'])],None,None);U.pend[r]=W.pend.pop(r);return W.sw[r]['E']
def install0(rows):
    """in place of replay104.inst0 (= cmp191.install)"""
    U.lz=[x['meta']['j']=='LzU' for x in rows];SW.install();ap,b0=BR.apply185,BN.EI.build
    def apply(eng,sl,todo,rid2row,hook):
        ap(eng,sl,todo,rid2row,hook)
        for r,a in todo:
            if a==['rsr'] and not U.lz[r]: own(sl.state['S'],r,sl)
    def build(*a,**k):
        eng,ctx=b0(*a,**k);ss=eng.state_store;base=ss.base;A=(base.plan,base._pd);B=(torch.load(os.environ['E194_PLANB'],map_location='cpu',weights_only=False)['plan'],{});B=({q:(torch.as_tensor(np.asarray(b)),torch.as_tensor(np.asarray(w)).float()) for q,(b,w) in B[0].items()},{});pf,st,jn=eng.prefill,eng.step,ss.join;c=[0]
        assert sorted(B[0])==sorted(A[0]) and all(B[0][q][z].dtype==A[0][q][z].dtype for q in B[0] for z in(0,1)),'plan files of two forms'
        def prefill(ids,*b,**q):
            r=c[0];c[0]+=1;assert list(ids)==rows[r]['prompt_ids']
            if U.lz[r]: return pf(ids,*b,**q)
            base.plan,base._pd=B
            try: return pf(ids,*b,**q)
            finally: base.plan,base._pd=A
        def join(sl,r,c1):      # the prompt's codes of an LzO row go to the second store
            if U.lz[r]: return jn(sl,r,c1)
            S,lay=sl.state['S'],ss.lay;sl.state['S']={j:dict(W.d[j],f32=d['f32'],mode=d['mode']) for j,d in S.items()};ss.lay=W.L
            try: return jn(sl,r,c1)
            finally: sl.state['S'],ss.lay=S,lay
        def step(sl,toks,m=None):
            z={r:U.pend.pop(r) for r in list(U.pend)};z={r:x for r,x in z.items() if sl.items[r] is not None};o=st(sl,toks,m)
            for r,x in z.items(): U.first[0]+=int((C.BUF['Y'][r]!=x).sum());U.first[1]+=x.numel()      # the kernel read exactly the converted codes (last layer)
            return o
        eng.prefill,eng.step,ss.join=prefill,step,join;return eng,ctx
    BR.apply185,BN.EI.build=apply,build
def finish(out,p,la,sx):
    """sx = cached tokens at the conversion, -1 never. -> list of failures"""
    bad=[];N=len(p);f=lambda D,z:torch.stack([D[q][z] if z is not None else D[q] for q in range(24)],1).cpu().numpy();a,b=f(C.CS,1)[...,0],f(W.cs,None);n=W.cnt.cpu().numpy();lz=np.array(U.lz)
    na=np.where(lz,np.where(sx>0,sx,la)-p,0);nb=np.where(lz,np.where(sx>0,la-sx,0),la-p)
    for r in range(N):
        if not ((a[r]==na[r]).all() and (b[r,...,0]==nb[r]).all() and n[r]==nb[r]): bad.append(('codec writes, first / second store',r,int(na[r]),a[r].min(),a[r].max(),int(nb[r]),b[r,...,0].min(),b[r,...,0].max(),int(n[r])))
    if U.first[0]: bad.append(('kernel decode of the converted state',U.first))
    k=[r for r in range(N) if lz[r] and sx[r]>0]
    if sorted(r for r in W.sw if lz[r])!=k: bad.append(('rows converted',k))
    print(f'[two139u] rows LzU {int(lz.sum())}, converted {len(k)}, LzO {int((~lz).sum())}; writes in the 8-bit store {int(na.sum())}, in the end plan\'s {int(nb.sum())}, both as counted by the kernels: {not bad}; kernel decode != torch decode in the first step after a conversion: {U.first[0]} of {U.first[1]} values',flush=True)
    if k: E=np.stack([W.sw[r]['E'] for r in k]);SW.report(E,'[two139u]');x=SW.over(E);print(f'[two139u] heads x rows over the re-encode limit of heads kept at 8 bit: {int(x.sum())} of {x.size}',flush=True);np.savez(out+'.sw.npz',rows=k,at=sx[k],err=E,bits=W.bits,csB=b[k])
    return bad
