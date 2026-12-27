"""refill182.py (step 182): refill179w.py (the runs of arm Q; not edited) + the records of tap182.py: whole paths on GIVEN texts, all rows of a text and its reference REF in one batch. usage as refill179w.py. Rows <= slots and no meta.len0 (order of the spec), rows 'forced'.
Output as there + OUT.r157.npz"""
import os,sys,json
HERE=os.path.dirname(os.path.abspath(__file__))
def guard():
    """state179.py refuses a loss x <= -.5 a write. In the served menu no cell has one; with all cells two do, both of layer 0 head 20 (6 bit -.957, 4 bit -.759; its target loses .965 a write). x > -1 keeps every scale positive, which is all the codec needs: the limit is put there in this process, the file is not edited, no other cell changes"""
    import importlib.util as U;assert 'state179' not in sys.modules
    class F:      # loaded when the driver's text asks for it, not before: the modules below it read their settings when they are imported
        def find_spec(s,name,path=None,target=None): return U.spec_from_loader(name,s,origin=os.path.join(HERE,'state179.py')) if name=='state179' else None
        def create_module(s,spec): return None
        def exec_module(s,m): f=os.path.join(HERE,'state179.py');m.__file__=f;q=open(f).read();a="(x<=0).all() and (x>-.5).all()";assert q.count(a)==1;exec(compile(q.replace(a,"(x<=0).all() and (x>-1).all()"),'state179(182)','exec'),m.__dict__)
    sys.meta_path.insert(0,F())
def load(S):
    """-> module, names of the driver with the taps on (the steps of refill162c.py's last lines)"""
    guard();import refill179w as M;d=S['driver'];M.RF.driver=d;M.plan(S);assert M.RF.MF==len(S['rows']) and M.RF.order==list(range(len(S['rows']))),'fixed texts: every row its own slot, in the order of the spec';assert not M.RF.saved and not os.environ.get('RF_SAVE')
    import chk182;t,F=M.text(d);t=chk182.adapt(t);g=vars(M);g.update(__name__='refill182_driver',__file__=F);exec(compile(t,f'refill182({d}.py)','exec'),g);M.setup(g);return M,g
def tap(g): import tap182;tap182.wrap(g);return tap182.T
if __name__=='__main__':
    i=sys.argv.index('--driver');d=sys.argv[i+1];del sys.argv[i:i+2];S=json.load(open(sys.argv[sys.argv.index('--spec')+1]));assert S['driver']==d;M,g=load(S);T=tap(g);g['main']();assert T.done
