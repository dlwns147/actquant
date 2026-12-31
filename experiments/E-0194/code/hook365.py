"""hook365.py (step 365): puts cut365.py (state cuts of a step together, rule 'each') into the text of the driver joint187 (state179.py), in memory. refill365.py calls adapted(); no file is edited.
E346_OLD=1: nothing is changed (with hook346.py's: old program, clock and record)"""
import os
MARK=('state179 as S158',"__import__('joint187')")
SUBS=(("for r,(n0,n1,a0,a1,dq,cx) in ev.items():","for r,(n0,n1,a0,a1,dq,cx) in __import__('cut365').ahead(globals(),s,sl,ev,CHK).items():"),
    ("e=S158.convert(s,sl,r,g,n,CHK,tally,J.bad);","e=__import__('cut365').convert(S158,s,sl,r,g,n,CHK,tally,J.bad);"),
    ("        if r in V2.U.pend: V2.U.pend[r]=xl_both(S,r,z,XL.m[r])","        if r in V2.U.pend and not __import__('cut365').fresh(r): V2.U.pend[r]=xl_both(S,r,z,XL.m[r])"),
    ("xl_build(eng);eng.prefill,","xl_build(eng);__import__('hook365').on(globals());eng.prefill,"))
def change(t):
    for a,b in SUBS: assert t.count(a)==1,('hook365: the driver has changed',t.count(a),a[:90]);t=t.replace(a,b)
    return t
def adapted(f):
    def adapt(t):
        t=f(t)
        if os.environ.get('E346_OLD')=='1' or not all(m in t for m in MARK) or 'fill300.on(S158' in t: print('[c365] state cuts as before',flush=True);return t
        t=change(t);print('[c365] state cuts of a step together',flush=True);return t
    return adapt
def on(g):
    """at the end of the engine's build"""
    S=g['S158'];XL=g['XL'];assert not XL.X.any() and not any(x.any() for x in S.X.xl) and not any(bool(f.any()) for m in S.X.M for f,_ in m.F.values()),'a store adds a loss: the pended matrix of cut365 would not be the one read'
    import cut365;cut365.reset()
