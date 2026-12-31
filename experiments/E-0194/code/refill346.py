"""refill346.py (step 346) = another refill file (env E346_BASE, default refill300.py; read at run time, not edited) with hook346.py: prompts kept as files (pcache346.py), cuts of a step done together (cut346.py, driver joint300 only). Usage, spec and outputs of the base; the results are the base's bit for bit (test346.py)
Run: go300.py refill179kq.py --base refill346.py --driver joint300 .. (k346.sh). For PM-KVQ arms: E346_BASE=refill214.py | refill184.py with their own driver
The driver's text is changed after the last change it gets (pkv179k.adapt), so the key of kept rows (RF_SAVE) stays the base's: rows kept by either program serve the other"""
import os,sys
_h346=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,_h346)
import pkv179k as _p346,hook346 as _k346
_p346.adapt=_k346.adapted(_p346.adapt);_f346=os.path.join(_h346,os.environ.get('E346_BASE') or 'refill300.py');__file__=_f346
exec(compile(open(_f346).read(),_f346,'exec'),globals())
