"""refill371o.py (step 371, arm O plain with the fast path) = refill365.py (read at run time, not edited) for the driver joint371, as refill365o.py for joint199; the encode of a cut is switched right after hook365.on (d371.hook). E346_BASE=refill371.py. Run through k371.sh"""
import os,sys
_o371=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,_o371)
import hook365 as _ho
assert _ho.MARK==('state179 as S158',"__import__('joint187')") and sum(b.count("__import__('hook365').on(globals())") for _,b in _ho.SUBS)==1,'hook365.py has changed';_ho.MARK=('state179 as S158',"__import__('joint371')");_ho.SUBS=tuple((a,b.replace("__import__('hook365').on(globals())","__import__('d371').hook(globals())")) for a,b in _ho.SUBS)
_g365=os.path.join(_o371,'refill365.py');__file__=_g365
exec(compile(open(_g365).read(),_g365,'exec'),globals())
