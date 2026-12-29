"""mk250.py (host) CELL..: step 250, a causal test of WHY step 248's answers break as JSON. Same rule, heads, thinking texts, sampling seeds and horizon (old n1 + 1,152) as mk248b.py; ONE change: the rise sits at the LAST multiple of 128 at or before </think>, not the first after it, so no answer token is written at 2 bit (up to 127 last thinking tokens are written at the higher widths too). Not deployable as it stands (the moment is known only at </think>): a bound for 'rise at </think> itself', which needs an engine change
Reason: gap248.txt (post hoc): unparsable 0 / 14.7 / 31.9 / 45.2 % by quartile of the number of answer tokens still written at 2 bit
FROZEN before any output. Closed puzzles, both cells pooled (step 248: 86 of 382 closed, 48 + 38, unparsable, 22.5 %): CAUSE if unparsable <= 8 %; NOT the cause if >= 15 %; between: part. Rule kept (then built with the rise at </think>) if total >= 88 at N8 .60 AND >= 83.5 at .50, the bars of step 248. Told beside XR and the choice by prompt (91.8 / 88.2)
Forecast (lead): unparsable 4 %; .60 88, .50 85"""
import inspect,json,sys,mk248b as Z,numpy as np
s=open(Z.__file__).read();P=(("def solve(M,p,T,n1,C):","def solve(M,p,T,n1,C,nh):"),("bh=min(p+T,n1+L)//128","bh=min(p+T,nh+L)//128"),("n1=-(-(p+k+1)//128)*128\n","nh=-(-(p+k+1)//128)*128;n1=(p+k)//128*128;assert p<n1<=p+k<nh\n"),
 ("solve(M,p,T,n1,C);t=","solve(M,p,T,n1,C,nh);t="),("_248{c}XCR#","_250{c}XCR#"),("arm='s248'+c,by='step 248'","arm='s250'+c,by='step 250'"),("n=f'q179c50V_z{c}{z}'","n=f'q179c50V_x{c}{z}'"),("if k>=T-1 or n1>=p+T","if k>=T-1 or nh>=p+T"))
for a,b in P: assert s.count(a)==1,a;s=s.replace(a,b)
exec(compile(s,'mk250','exec'),dict(__name__='__main__',__file__=Z.__file__))
