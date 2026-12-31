"""nb378/sitecustomize.py (step 378): the opt-in switch of nb378.py. With this folder on PYTHONPATH, pkv179k and cut346 are changed in memory right after they are imported; no file is edited, every other program is untouched (nothing is imported or printed here).
The sitecustomize this one hides (the system's, or d367's) is run too"""
import sys,os
_d=os.path.dirname(os.path.abspath(__file__))
class _Find:
    """hands the import on to the normal finders; afterwards nb378.after(module)"""
    names={'pkv179k','cut346'};busy=set()
    @classmethod
    def find_spec(k,name,path=None,target=None):
        if name not in k.names or name in k.busy: return None
        import importlib.util as iu;k.busy.add(name)
        try: s=iu.find_spec(name)
        finally: k.busy.discard(name)
        if s is None or s.loader is None: return s
        run=s.loader.exec_module
        def exec_module(m):
            run(m);p=os.path.join(os.path.dirname(_d),'nb378.py');q=iu.spec_from_file_location('nb378',p)
            if 'nb378' not in sys.modules: n=iu.module_from_spec(q);sys.modules['nb378']=n;q.loader.exec_module(n)
            sys.modules['nb378'].after(m)
        s.loader.exec_module=exec_module;return s
sys.meta_path.insert(0,_Find)
for _p in sys.path:
    _f=os.path.join(_p or '.','sitecustomize.py')
    if os.path.abspath(os.path.dirname(_f))!=_d and os.path.exists(_f): exec(compile(open(_f).read(),_f,'exec'),{'__name__':'sitecustomize','__file__':_f});break
