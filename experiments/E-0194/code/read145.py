"""read145.py [a|b] [1] [K|H] (host): arm JR beside JK, JS and the rival K (H only if named or K is not graded, told as OTHER CARD KIND): JR - JK, JR - JS, JR - rival, paired, items resampled as read144.py (its text is read at run time, not edited; hash pinned). No verdict: none is frozen here. 1 = seed 1 alone (N8: K has only that seed)
Times told: the rival's first lowering, the conversion of JS, the conversion of JK = JR's"""
import os,sys,hashlib
F=os.path.join(os.path.dirname(os.path.abspath(__file__)),'read144.py');s=open(F).read();h=hashlib.md5(s.encode()).hexdigest();assert h=='7e6e8415b5202d288acdc088aad7006b',('read144.py has changed',h)
def rep(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a);s=s.replace(a,b)
rep("import mk144 as X","import mk145 as X");rep("JK=f'd44{c}JK')","JK=f'd44{c}JK',JR=f'd45{c}JR')");rep("{RV,'JS'}<=set(V)","{RV,'JR'}<=set(V)")
rep("X.glob.glob(X.R+f'bd44{c}J[SK]_[0-9][0-9].json')","X.glob.glob(X.R+f'bd4[45]{c}J[SKR]_[0-9][0-9].json')");rep("(('JS',RV),('JK',RV),('JK','JS'))","(('JR','JK'),('JR','JS'),('JR',RV))",2)
i=s.index("v=D['JS'+RV];print(");s=s[:i]+"if OC: print(OC)\nif c=='a' and one: print('(seed 1 alone)')\n"
exec(compile(s,'read145(read144.py)','exec'),globals())
