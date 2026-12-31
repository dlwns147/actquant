"""cut381/sitecustomize.py (step 381): the opt-in switch of cut381.py. With this folder on PYTHONPATH, cut365 is changed in memory right after it is imported; no file is edited, nothing is imported or printed here.
The sitecustomize files this one hides are run too, each once; nb378/ may stand before or after this folder"""
import sys,os
_d=os.path.dirname(os.path.abspath(__file__))
def _files(): return [f for f in(os.path.join(p or '.','sitecustomize.py') for p in sys.path) if os.path.exists(f)]
if not hasattr(sys,'_sc381'):
    class _Find:
        """hands the import on to the normal finders; afterwards cut381.after(module)"""
        busy=set()
        @classmethod
        def find_spec(k,name,path=None,target=None):
            if name!='cut365' or name in k.busy: return None
            import importlib.util as iu;k.busy.add(name)
            try: s=iu.find_spec(name)
            finally: k.busy.discard(name)
            if s is None or s.loader is None: return s
            run=s.loader.exec_module
            def exec_module(m):
                run(m);q=iu.spec_from_file_location('cut381',os.path.join(os.path.dirname(_d),'cut381.py'))
                if 'cut381' not in sys.modules: n=iu.module_from_spec(q);sys.modules['cut381']=n;q.loader.exec_module(n)
                sys.modules['cut381'].after(m)
            s.loader.exec_module=exec_module;return s
    sys.meta_path.insert(0,_Find);sys._sc381={os.path.abspath(os.path.dirname(f)) for f in _files()[:1]}|{_d}      # python itself has run the first one
for _f in _files():
    _p=os.path.abspath(os.path.dirname(_f))
    if _p not in sys._sc381: sys._sc381.add(_p);exec(compile(open(_f).read(),_f,'exec'),{'__name__':'sitecustomize','__file__':_f});break
