"""refill365.py (step 365) = refill346.py (read at run time, not edited; base file by env E346_BASE as there) with hook365.py: state cuts of a step done together for the driver joint187 (arm X). Usage, spec and outputs of the base; the results
are the base's bit for bit (t365.sh). Run: go183.py refill179kq.py --base refill365.py --driver joint187 .. (k365.sh). The key of kept rows (RF_SAVE) stays the base's"""
import os,sys
_h365=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,_h365)
import pkv179k as _p365,hook365 as _k365
_p365.adapt=_k365.adapted(_p365.adapt);_f365=os.path.join(_h365,'refill346.py');__file__=_f365
exec(compile(open(_f365).read(),_f365,'exec'),globals())
