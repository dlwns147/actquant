"""read210a.py (container, CPU; from the host: gr210a.sh) = read179a.py (its text read here, not edited) that knows arm T of step 210 (driver joint210, ledger by verify179.py as arm X)
  end 50 a T | grade 50 a T | read 50 a --lead T --arms T,X"""
import os,sys
_f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'read179a.py');_s=open(_f).read()
for _a,_b in(("NAME=dict(","NAME=dict(T='T ours, X + dither at 3 bit',"),("'joint199','joint202')","'joint199','joint202','joint210')"),('"run185w.sh" if a=="Z" else','"run185w.sh" if a=="Z" else "k210.sh" if a=="T" else')): assert _s.count(_a)==1,('read179a.py has changed',_a);_s=_s.replace(_a,_b)
SRC=_s
if __name__=='__main__': exec(compile(_s,_f,'exec'),globals())
