"""refill300.py (step 300): refill207.py's text (read at run time, not edited) for the driver joint300.py. Usage, spec, outputs as refill179w.py; free generation: go300.py refill179kq.py --base refill300.py --driver joint300 (paired replay: refill300p.py)
A new text in a slot: the FILL ring is emptied by fill300.sync_rows before its first step"""
import os
_r3=os.path.dirname(os.path.abspath(__file__));_w3=os.path.join(_r3,'refill207.py');_v3=open(_w3).read()
assert _v3.count("'joint207'")==2,'refill207.py has changed';_v3=_v3.replace("'joint207'","'joint300'")
exec(compile(_v3,_w3,'exec'),globals())
