"""kivi353.py SCRIPT ARGS (step 353): SCRIPT with kp353/win179.py in place of win179.py: the prompt reads exact K and V, as KIVI (KIVI/models/llama_kivi_original.py:191) and search/model/KIVICache.py's one-pass prefill do. The 8-bit (or fixed) STATE rule of the prompt is unchanged.
Env G353 = go300.py: that program runs SCRIPT (arm G). RF_STORE gets a mark, so kept rows (RF_SAVE) of the old prompt rule are never taken"""
import os,sys,atexit,importlib.util
_h=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,_h);assert 'win179' not in sys.modules
_s=importlib.util.spec_from_file_location('win179',os.path.join(_h,'kp353','win179.py'));_m=importlib.util.module_from_spec(_s);sys.modules['win179']=_m;_s.loader.exec_module(_m)
os.environ['RF_STORE']=os.environ.get('RF_STORE','')+'KP353';atexit.register(lambda:print(f'[k353] prompt attention passes on exact K and V: {getattr(_m.S,"kp353",0)}',flush=True))
_g=os.environ.get('G353');sys.argv=([os.path.join(_h,_g)] if _g else [])+sys.argv[1:]
_f=sys.argv[0] if _g else os.path.join(_h,sys.argv[0]);sys.argv[0]=_f;__file__=_f;exec(compile(open(_f).read(),_f,'exec'),globals())
