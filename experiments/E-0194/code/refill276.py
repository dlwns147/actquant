"""refill276.py (step 276b) = refill179kq.py + refill179k.py (texts read at run time, not edited) with the state in the KV pool and without the FP32 slab (state276.py). Usage, spec, outputs as refill179kq.py: refill276.py --base refill187.py|refill184.py|refill214.py|refill179w.py --driver .. --spec S --out O
E276=0: the present engine, only with state276's tap (S276_TAP). The new files are part of the key of kept rows (RF_SAVE)"""
import os
_p6=os.path.dirname(os.path.abspath(__file__));_f6=os.path.join(_p6,'refill179kq.py');_t6=open(_f6).read()
def _in6(s):
    for a,b in(("('pkv179k.py','attn179k.py')","('pkv179k.py','attn179k.py','state276.py','kern276.py')"),("return pkv179k.adapt(t),F","import state276;return state276.adapt(pkv179k.adapt(t)),F")): assert s.count(a)==1,('refill179k.py has changed',a);s=s.replace(a,b)
    return s
_a6="exec(compile(open(_e).read(),_e,'exec'),globals())";assert _t6.count(_a6)==1,'refill179kq.py has changed'
__file__=_f6;exec(compile(_t6.replace(_a6,"exec(compile(_in6(open(_e).read()),_e,'exec'),globals())"),_f6,'exec'),globals())
