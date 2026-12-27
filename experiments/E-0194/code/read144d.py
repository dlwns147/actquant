"""read144d.py = read144c.py on the scores of score24.py. read144c.py [1] [K|H] (host): step 144 on N16 (limit 24,576) = read144.py (its text is read at run time, not edited; hash pinned) with the frozen rule of plan.md 12-27 08:36: JK - K right by the limit, 95 %, items resampled: PAYS above 0, DEAD if the upper end < +1.5, else OPEN. 1 = seed 1 alone (parts 00 to 07; the frozen reading), else both seeds
Rival K = arm H's specs on L40S (track kv, d40cK); H only if named or if K is not graded, told as OTHER CARD KIND (d40cH ran on RTX PRO 6000 and RTX 6000 Ada). Beside: JS - K, JK - JS, ended, maths / puzzles, right by the rival's first lowering and by the two conversions of the state"""
import os,sys,hashlib
F=os.path.join(os.path.dirname(os.path.abspath(__file__)),'read144.py');s=open(F).read();h=hashlib.md5(s.encode()).hexdigest();assert h=='7e6e8415b5202d288acdc088aad7006b',('read144.py has changed',h)
def rep(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a);s=s.replace(a,b)
rep("c=next((v for v in sys.argv[1:] if v in('a','b')),'a')","c='c'");rep("{'a':'N4','b':'N8'}[c]","'N16'");rep("{RV,'JS'}<=set(V)","{RV,'JK'}<=set(V)")
i=s.index("v=D['JS'+RV];print(");s=s[:i]+"v=D['JK'+RV];print(f'FROZEN (JK - {RV}){OC}:','PAYS' if v[1]>0 else 'DEAD' if v[2]<1.5 else 'OPEN',P(v),'(seed 1)' if one else '(both seeds)')\n"
n=s.count('results/pu_');assert n>=2,n;s=s.replace('results/pu_','results/pu24_')      # scored at 24,576 tokens (score24.py); the pu_ files cut maths at 16,384
# the rival's first lowering is a property of the text and the cap: from JS's specs, so it is known even if JS is not graded
exec(compile(s,'read144c(read144.py)','exec'),globals())
