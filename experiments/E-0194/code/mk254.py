"""mk254.py (host) c50: step 254 (review 1229-0945 D3), arm XS = arm XE of step 249 with ONE change: at first full memory only the 162 SLOW cheap heads go to 2 bit, not all 573. The missing cell of {slow only, all 573} x {token 0, first full}. DIAGNOSIS: the 162 were found with labels on calibration items
FROZEN before any output, N16 .50, thinking half: texts that can still be right = closed (+ end-rule cases). The answer half is bought only if >= 363 of 400 (choice by prompt 355 + 2 points; XE has 352 + 8 = 360, XW 348). Puzzles close >= 90 % and maths >= 88 % = the 411 fast heads cost the puzzles and the slow ones earn the maths; puzzles <= 86 % = the fast heads are not the reason
Forecast (lead): maths 88, puzzles 89, 354 texts: not enough"""
import os
s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'mk249.py')).read()
P=(("W0+=np.where(w_==2)[0].tolist();assert np.load(A+'E-0194/set248.npy').tolist()==W0;","W0+=sorted(int(h) for h in np.load(A+'E-0194/sets220.npz')['slow162']);assert len(W0)==162;"),("q['arm']+='E'","q['arm']+='S'"),("X, 573 heads (its N16 .50 end state)","X, the 162 slow cheap heads"),("f'{c}XE')","f'{c}XS')"),("q179{c}XE{z}.json'","q179{c}XS{z}.json'"))
for a,b in P: assert s.count(a)==1,a;s=s.replace(a,b)
exec(compile(s,'mk254','exec'),dict(__name__='__main__',__file__=os.path.join(os.path.dirname(os.path.abspath(__file__)),'mk249.py')))
