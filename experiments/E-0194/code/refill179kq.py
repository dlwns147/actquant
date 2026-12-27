"""refill179kq.py (step 179) = refill179k.py (read at run time, not edited; same usage and outputs) with the light end check of full179k.py. For N16 on; a cell stays on one engine. The numbers are the same, so kept rows (RF_SAVE) keep their key"""
import os,atexit
_p=os.path.dirname(os.path.abspath(__file__));import full179k as _F;_F.on();print('[full179k] end check with the light ledger copy',flush=True)
if os.environ.get('FULL179_CHECK')=='1': atexit.register(lambda _F=_F:print(f'[full179k] {_F.n[0]} copies, {_F.n[1]} compared with deepcopy: same',flush=True))
_e=os.path.join(_p,'refill179k.py');__file__=_e;exec(compile(open(_e).read(),_e,'exec'),globals())
