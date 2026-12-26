"""inject131.py (step 131): inject121d.py with other rows: injected at f 1 / .99, the same with live KV rerounding, and the live codec three times (state at the switch times 1 + e, e = 0, 1e-5, -1e-5, carried by fc of a live row). usage as inject121d.py"""
import os
s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'inject121d.py')).read()
def r(a,b):
    global s
    assert s.count(a)==1,a;s=s.replace(a,b)
i=s.index("R=[('zero','I7','all',0,0,0,0)]");j=s.index("    W=np.array(P.W);f=lambda i")
s=s[:i]+"""R=[('zero','I7','all',0,0,0,0)]
    for p in('I7','HX'): R+=[(f'{p}_inj',p,'all',1.,1.,0,0),(f'{p}_inj99',p,'all',.99,.99,0,0),(f'{p}_kv',p,'all',1.,1.,1,0),(f'{p}_kv99',p,'all',.99,.99,1,0),(f'{p}_live',p,'all',0,0,1,1),(f'{p}_live_b',p,'all',1e-5,0,1,1),(f'{p}_live_c',p,'all',-1e-5,0,1,1)]
    R+=[('zero2','HX','all',0,0,0,0)]
"""+s[j:]
r("Ml=P.narrow(S0[(X.ti[L][:,None]*32+h).flatten()],cl,tl-1)","Ml=P.narrow(S0[(X.ti[L][:,None]*32+h).flatten()]*(1+fc[i]),cl,tl-1)")
exec(compile(s,'inject131','exec'))
