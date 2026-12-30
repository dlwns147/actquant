"""first304.py (p152's free test, post hoc): step 304, FIRST failure of each counter in each arm, by kind, and required lines lost after it"""
import numpy as np,grade304 as g,collections
K=('wrong instruction','wrong recall','wrong sum','line missing or form')
for a in('XZ','XL','FL'):
    Y=g.A[a][0];n=collections.Counter();lost=collections.Counter()
    for i,(s,P) in enumerate(g.I):
        by=collections.defaultdict(list)
        for j,(c,_,_) in enumerate(P): by[c].append(j)
        for c,J in by.items():
            for k,j in enumerate(J):
                r=Y[i,j]
                if r[4]>0: continue
                kind=K[3] if r[3] else K[0] if r[1] else K[1] if r[0] else K[2];
                if j>=g.A[a][3][i]: kind='after the last line written'
                n[kind]+=1;lost[kind]+=sum(Y[i,q,4]==0 for q in J[k:]);break
    print(a,{k:(n[k],round(lost[k]/720,1)) for k in n},'= (counters that fail first this way, points of right lines lost from there on)')
