"""refill443.py (step 443) = refill399d.py (text read at run time, not edited; arm O's constants, no write correction) for the driver joint443.py: the write rule by head, grouped cuts by cut443.py. Usage and outputs as refill300.py's, + OUT.s443.npz
Kept rows (RF_SAVE) are refused: the sums of folds and the rules of kept rows are not in their files. kivi358.py switches them off anyway"""
import os,sys
_h443=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,_h443);assert not os.environ.get('RF_SAVE'),'refill443: no kept rows'
import cut443 as _c443
_c443.finder();_v443=open(os.path.join(_h443,'refill399d.py')).read();_w443=open(os.path.join(_h443,'refill300.py')).read()
for _a443,_b443 in(("import joint300 as _jz\n","import joint443 as _jz\n"),("(\"PB=SPEC['pb'];import fill300;\",\"PB=SPEC['pb'];S158.constants.__defaults__=('V207none',);import fill300;\")","(\"PB=SPEC['pb'];import fill443 as fill300;\",\"PB=SPEC['pb'];S158.constants.__defaults__=('V207none',);import fill443 as fill300;\")"),
    ("exec(compile(open(_fz).read(),_fz,'exec'),globals())","exec(compile(_w443,_fz,'exec'),globals())")): assert _v443.count(_a443)==1,('refill399d.py has changed',_v443.count(_a443),_a443);_v443=_v443.replace(_a443,_b443)
assert _w443.count("\"'joint300'\"")==1,'refill300.py has changed';_w443=_w443.replace("\"'joint300'\"","\"'joint443'\"")
exec(compile(_v443,os.path.join(_h443,'refill399d.py'),'exec'),globals())
