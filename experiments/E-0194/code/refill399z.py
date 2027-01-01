"""refill399z.py (step 399 b) = refill339.py (read, not edited) with arm O's constants: no write correction at any width (U{w}o, b = c = 0, as joint199 / joint371), so that 'each' rows here are arm Oz's store and a 'fill' row differs from them in the write rule ALONE. Driver joint300 (k399z.sh, through kivi358.py: prompt exact in every row, E190_LAM=0: no read-shaped rounding). V207none = no file: constants for shorter queues (V207, fitted beside U8z) are not loaded, only K = 8 is used"""
import os,sys
_hz=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,_hz)
import joint300 as _jz
_tz=_jz.text
def _textz():
    s,F=_tz()
    for a,b in(("CASES=(('U8','U8z','A2','A2'),)","CASES=(('U8','U8o','A2','A2'),)"),("assert SPEC['cmp']==C.NAME=='U8z' and","assert SPEC['cmp']==C.NAME=='U8o' and"),("__import__('joint187').files(C,SPEC['mid'])","__import__('joint199').files(C,SPEC['mid']) and not C.CO.any()"),("PB=SPEC['pb'];import fill300;","PB=SPEC['pb'];S158.constants.__defaults__=('V207none',);import fill300;")): assert s.count(a)==1,('refill399z: the text has changed',s.count(a),a);s=s.replace(a,b)
    return s,F
_jz.text=_textz;_fz=os.path.join(_hz,'refill339.py');__file__=_fz
exec(compile(open(_fz).read(),_fz,'exec'),globals())
