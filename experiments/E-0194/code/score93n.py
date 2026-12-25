import re
"""score93n.py x (host): score93.py's natural half only, plus finished / broken counts"""
import os;s=open(os.path.dirname(os.path.abspath(__file__))+'/score93.py').read();i=s.index('AR=dict(EX=');h=s[:s.index("if sys.argv[1]=='natural'")]
b=s[i:].replace("J=json.load(open(od+'/d93_forced.json'));print('forced: number, answers not closed',J['info']);F={'n93'+k:v for k,v in J['forced'].items()};F.update(json.load(open(od+'/d88_forced.json'))['forced'])","F={}").replace(" and all(n in F for n in AR.values())","").replace("F[AR[a]]","F.get(AR[a],{})")
b=re.sub(r"for f,m in\(\(0,'natural'\),\(1,'deadline'\)\)","for f,m in((0,'natural'),)",b)
exec(h+b)
for a in AR: J=[k for k in I0 if k[0]=='zebra' and P[a][k][1]<=8192 and not P[a][k][2]];print(a,'finished %d of 746, maths %d; wrong among finished puzzles %.1f %%'%(sum(P[a][k][1]<=8192 and not P[a][k][2] for k in I0),sum(P[a][k][1]<=8192 and not P[a][k][2] for k in I0 if k[0]=='math'),100-np.mean([one(a,k,0) for k in J])))
