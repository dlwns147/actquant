"""read211a.py (container, CPU; from the host: gr211a.sh) = read210a.py's text (read179a.py that knows arm T; neither edited) that knows arm B of step 211 too (driver joint211, ledger by verify179.py as arm X)
  end 50 a B | grade 50 a B | read 50 a --lead B --arms B,X (or B,X,T)"""
import os,sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import read210a as T;_f,_s=T._f,T.SRC
for _a,_b in(("NAME=dict(","NAME=dict(B='B ours, X without the dither at 2 bit',"),("'joint202','joint210')","'joint202','joint210','joint211')"),('"k210.sh" if a=="T" else','"k210.sh" if a=="T" else "k211.sh" if a=="B" else')): assert _s.count(_a)==1,('read210a.py has changed',_a);_s=_s.replace(_a,_b)
if __name__=='__main__': exec(compile(_s,_f,'exec'),globals())
