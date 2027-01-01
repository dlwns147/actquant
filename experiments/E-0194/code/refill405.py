"""refill405.py (step 405) = refill399z.py (read, not edited: constants zero, rows with exact state / KV allowed) with the write rule 'roll' (meta.wr, kern405.py) beside 'each' and 'fill'. Driver joint300, through k405.sh"""
import os,sys
_f4=os.path.join(os.path.dirname(os.path.abspath(__file__)),'refill399z.py');sys.path.insert(0,os.path.dirname(_f4))
import exact300 as _e4
_e4.on=(lambda f:lambda state,rows:__import__('kern405').on(f,state,rows))(_e4.on)
__file__=_f4;exec(compile(open(_f4).read(),_f4,'exec'),globals())
