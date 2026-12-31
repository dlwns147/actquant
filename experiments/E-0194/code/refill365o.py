"""refill365o.py (step 370, arm O with the fast path) = refill365.py (read at run time, not edited) for the driver joint199: its text carries __import__('joint199') where arm X's carries joint187, so the mark of hook365.py is changed and nothing else. E346_BASE=refill199.py. The state cuts copy stored bytes; b and c enter at writes only. Run through k365o.sh"""
import os,sys
_o365=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,_o365)
import hook365 as _ho
assert _ho.MARK==('state179 as S158',"__import__('joint187')"),'hook365.py has changed';_ho.MARK=('state179 as S158',"__import__('joint199')")
_g365=os.path.join(_o365,'refill365.py');__file__=_g365
exec(compile(open(_g365).read(),_g365,'exec'),globals())
