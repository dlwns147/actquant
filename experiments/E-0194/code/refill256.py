"""refill256.py (step 256) = refill235.py (paired replay; read at run time, not edited) + WHO CARRIES THE LASTING ERROR: a row with meta.fix has, one token after its 2-bit stretch has ended (meta.st[1] = e; when the slot holds e + 1 cached tokens, all its heads back at the reference's widths), a part of its memory overwritten by the reference row's of the same group and step:
  K  the KV cache: every stored page (codes, scales) of all 64 units and both rings of recent tokens; the state keeps its error
  S  the recurrent state: codes, scales, write queue of every head in every store, FP32 slab, conv states; the KV keeps what was written during the stretch
  B  both: from then on the row must equal the reference bit by bit (KL exactly 0): the check that K and S together are the whole memory
Printed a row: '[r256] ..'. Rows without meta.fix: refill235.py's, step for step"""
import os
_f256=os.path.join(os.path.dirname(os.path.abspath(__file__)),'refill235.py');_s256=open(_f256).read()
def fix256(sl,live,ref):
    import sys,torch
    for r,k in zip(live,ref):
        m=sl.items[r]['x']['meta'];f=m.get('fix')
        if not f or sl.items[r].get('fx') or int(sl.lens[r])<m['st'][1]+1: continue
        assert int(sl.lens[r])==int(sl.lens[k])==m['st'][1]+1,'late';sl.items[r]['fx']=1
        X=sys.modules['state207'];g=sys.modules['pkv179k'].G['g'];o=g['J'].ov;n=[]
        assert all(torch.equal(X.X.at[q][r],X.X.at[q][k]) and torch.equal(X.X.kq[q][r],X.X.kq[q][k]) for q in range(24)),'widths of the heads differ'
        assert (o.n[:,r]==o.n[:,k]).all() and (o.w[:,r]==o.w[:,k]).all(),'KV widths differ'
        if f in 'KB':
            for q in(0,1):
                for w in(2,3,4):
                    a,h=(o.w[:,r,:,q]==w).nonzero()
                    for a_,h_ in zip(a,h):
                        N=int(o.n[a_,r,h_,q]);i,j=(o.t(o.h[a_,z,h_,:N,6*q:6*q+6]) for z in(r,k));n.append(int((o.C[i[:,:w]]!=o.C[j[:,:w]]).any(-1).sum()));o.C[i[:,:w]]=o.C[j[:,:w]].clone();o.S[i[:,4]]=o.S[j[:,4]].clone()
            for i in X.X.eng.att:
                for y in(sl.cache.layers[i].wk,sl.cache.layers[i].wv): y[r]=y[k].clone()
        c=set();rest=set()
        if f in 'SB':
            for _,e in X.stores(sl.state['S']):
                for d in(e.values() if isinstance(e,dict) else e):
                    for u,y in d.items():
                        if u in('codes','aux','f32',*X.QN) and torch.is_tensor(y) and y.dim()>1 and y.shape[0]==lsm_rows(sl): y[r]=y[k].clone();c.add(u)
                        else: rest.add(u)
            v=0
            for i,L in enumerate(sl.cache.layers):
                for nm in('conv_states','recurrent_states'):
                    for y in (getattr(L,nm,None) or {}).values():
                        if torch.is_tensor(y) and y.dim()>1 and y.shape[0]==lsm_rows(sl): y[r]=y[k].clone();v+=1;c.add(nm)
        print(f"[r256] {sl.items[r]['x']['rid']} fix {f} at {int(sl.lens[r])}: KV pages that differed {sum(n)}, state parts copied {sorted(c)}, left {sorted(rest)}",flush=True)
def lsm_rows(sl): return len(sl.items)
for _a,_b in (("    return out.numpy()\n","    fix256(sl,live,ref);return out.numpy()\n"),): assert _s256.count(_a)==1;_s256=_s256.replace(_a,_b)
exec(compile(_s256,_f256,'exec'),globals())
