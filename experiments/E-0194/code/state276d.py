"""state276d.py (step 276d) = state276c.py with its repair; plan, lay6 and the reasons are there. refill276d.py calls adapt(text)
WRONG IN 276c  the state store of EVERY arm is engine98k.FastStoreK, whose _scratch is engine98u's: one step matrix, named SS, and NO SO, since long ago. state276c replaced FastStore._scratch, the parent's, which nobody calls: so
  - finish() asked for ss.SSf, which only the parent makes: AttributeError in every arm, X too
  - X's C.BUF['Y'] was still a matrix of its own (200 MiB at 100 slots)
  - 'SO, 200 MiB in both arms' was never held: that much less is saved, and it belongs to what is not yet named
HERE  _scratch is left as it is. X: the engine's own store gets a wrapper (make) that points C.BUF['Y'] at SS when SS is made, before the first launch and so before the graph is captured
ENV as state276c.py"""
import inspect,os,torch
import state276 as Z, pkv179k as PK
from state276c import plan,lay6,REC
def __getattr__(n): return getattr(Z,n)
def probe(): import mem276d;return mem276d
def make(g,eng,rows):
    st=Z.make(g,eng,rows)
    if not Z.ON: return st
    ss=eng.state_store;assert type(ss).__name__=='FastStoreK' and ss.SS is None and ss.SO is None,('another state store, or used before the driver',type(ss).__name__)
    if Z.T.joint:
        S=Z.G['S158'];u=ss._scratch
        def scratch(H):
            new=ss.SS is None;o=u(H)
            if new: assert S.step159 is S.step183 and not S.C.KEEP_T and 'Y' not in S.C.BUF,'only for the fused kernels: they alone never write SS';S.C.BUF['Y']=ss.SS
            return o
        ss._scratch=scratch
    return st
def bind(g):
    Z.bind(g)
    if not Z.ON: return
    PR=Z.G['PR'];assert not PR._PL,'a layout was used before the driver';PR._plan=plan;Z.lay6=lay6
    s=inspect.getsource(PK.lowers);a,b='al=lambda:{(i,o):st.pages(o,i,r,0,n) for','al=lambda:{(i,o):st.pages(o,i,r,0,n).cpu() for';assert s.count(a)==1,'pkv179k.lowers has changed';exec(compile(s.replace(a,b),PK.__file__+' lowers, copies on the host','exec'),PK.__dict__)
    if os.environ.get('MEM276')=='1': probe().bind(Z,g)
def finish(out):
    Z.finish(out)
    if not Z.ON: return
    ss=Z.T.eng.state_store;m=2**20;assert not Z.G['PR']._PL,'index tensors were kept';assert ss.SS is not None and ss.SO is None,'SO is there'
    if Z.T.joint: assert Z.G['S158'].C.BUF['Y'].data_ptr()==ss.SS.data_ptr(),'Y is a matrix of its own'
    n=sum(x.numel()*8 for o in REC.values() for q in o.values() for x in(q[0],q[1],*(a for a,_ in q[3])))
    print(f'[state276] 276d: no index tensors kept ({len(REC)} layouts, {n/m:.2f} MiB of start places), one step matrix SS of {ss.SS.numel()*4/m:.1f} MiB, no SO'+(', Y of the last layer in SS' if Z.T.joint else '')+', copies of the KV check on the host',flush=True)
    if os.environ.get('MEM276')=='1': probe().finish(out)
def adapt(s):
    s=Z.adapt(s);a='import state276 as Z6;';assert s.count(a)==1;return s.replace(a,'import state276d as Z6;')
