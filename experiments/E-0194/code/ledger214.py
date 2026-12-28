"""ledger214.py (step 214; host or container) = mk179.py (text read at run time, not edited; same commands: check SPEC [OUT] ..) for PM-KVQ rows whose fixed state is not 8 bit everywhere.
mk179.walk charges every PMK row UB = 14,598,240 B. Here a PMK row that names its state bytes (meta.state, written by mk214.py from the widths of wid214.json) is charged those; a row without the word is charged UB as before, so arms N, P, M, C give the old numbers.
  bytes(n) = state + WIN + 32,768 (exact first token) + 8 (n // 128) PQ[w];  nbp(M, st) = blocks that fit with every layer at 2 bit under cap M beside a state of st bytes
run214w.sh and k214.sh check their outputs with this file, not with mk179.py"""
import os
_d=os.path.dirname(os.path.abspath(__file__));_f=os.path.join(_d,'mk179.py');_s=open(_f).read()
for _a,_b in(("b=UB+WIN+T1+8*q*PQ[w];k=[w]*8","b=m.get('state',UB)+WIN+T1+8*q*PQ[w];k=[w]*8"),("nbp=lambda M:(M-UB-WIN-T1)//(8*PQ[2])","nbp=lambda M,st=UB:(M-st-WIN-T1)//(8*PQ[2])")): assert _s.count(_a)==1,('mk179.py has changed',_a);_s=_s.replace(_a,_b)
exec(compile(_s,_f,'exec'),globals())
