"""mk251.py (host): step 251, the ANSWER half of arm XE at N16 .50 (step 249: the 573 heads go to 2 bit when memory is first full). At the last multiple of 128 at or before </think> (step 250's bound) X's queue is solved again from the top for the bytes at (first multiple after </think>) + 1,536 (95 % answer length of X at N16, 1,405, to whole blocks); a text that closes BEFORE memory was first full was never cut and has no rise: X's queue goes on. No label chooses a head, moment or width
FROZEN before any output, N16 .50, all 400 texts, items bootstrap. The thinking half was between its two bars (puzzles close 86.0; 87 go, 82 dead), so this run decides: KEPT if total >= 83.8 (labelled XR 79.8 + 4) and puzzles >= 82; DEAD if total < 79.8. Told beside the choice by prompt (88.8), X 65.5, XW 77.8, PM-KVQ 52.5
Forecast (lead): 84.5 (maths 87, puzzles 82)"""
import mk248b as Z
s=open(Z.__file__).read();P=(("def solve(M,p,T,n1,C):","def solve(M,p,T,n1,C,nh):"),("bh=min(p+T,n1+L)//128","bh=min(p+T,nh+L)//128"),("L=1152\n","L=1536\n"),
 ("    for i in C: q[i]=len(H[i])\n","    fst=1\n"),("s=float(S.UB)-len(C)*(S.B[4]-S.B[0]);E=[(p,'s',i,2) for i in C];","s=float(S.UB);E=[];"),
 ("        if n==n1:\n","        if n>=n1 and fst: fst=2 if n==n1 or fst==2 else fst\n        if n<n1 and fst and s+S.WIN+b*(S.B4-(S.SV*cut).sum())>M:\n            fst=0;s-=len(C)*(S.B[4]-S.B[0]);E+=[(n,'s',i,2) for i in C]\n            for i in C: assert q[i]==0;q[i]=len(H[i]);r[i]=np.inf\n        if n==n1 and not fst:\n"),
 ("n1=-(-(p+k+1)//128)*128\n","nh=-(-(p+k+1)//128)*128;n1=(p+k)//128*128;assert p<n1<=p+k<nh\n"),("solve(M,p,T,n1,C);t=","solve(M,p,T,n1,C,nh);t="),("if k>=T-1 or n1>=p+T","if k>=T-1 or nh>=p+T"),
 (";assert c[0]=='b','L is measured at N8'",";assert c[0]=='c'"),("q179{c}XC{z}.json'))","q179{c}XE{z}.json'))"),("q179{c}XC{z}.jsonl","q179{c}XE{z}.jsonl"),("_248{c}XCR#","_251{c}XER#"),("arm='s248'+c,by='step 248'","arm='s251'+c,by='step 251'"),("n=f'q179c50V_z{c}{z}'","n=f'q179c50V_e{c}{z}'"),
 ("print(n,len(R),'texts of'","print('closed before the first cut, no rise:',len(R)-len(st_));print(n,len(R),'texts of'"))
for a,b in P: assert s.count(a)==1,a;s=s.replace(a,b)
exec(compile(s,'mk251','exec'),dict(__name__='__main__',__file__=Z.__file__))
