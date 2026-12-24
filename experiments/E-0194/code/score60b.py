"""score60b.py: step 60b (mk194t3.py): log-odds of '.",' against '."' per text, exact state + one part of DB7's law; contrasts, bootstrap over texts"""
import json,numpy as np
B='/SSD/actquant_rloop/E-0194/b/';A=('T0','TA','TW','TD','TX','TH','TV');V={};C={}
for a in A:
    for i in(0,1):
        for r in map(json.loads,open(B+f'ansT_{a}_{i}.jsonl')): m=r['meta'];assert r['gen'][-1]==m['tok'];V[a,r['group'],m['tok']]=r['st'][-1][0];C[r['group']]=m['broken']
rg=np.random.default_rng(0)
for b,n in((0,'unselected right texts'),(1,'broken texts (picked)')):
    K=[k for k in sorted(C) if C[k]==b];j=rg.integers(0,len(K),(10000,len(K)));o={a:np.array([V[a,k,10152]-V[a,k,1149] for k in K]) for a in A};print('##',n,len(K),{a:'log-odds %.2f, comma missing %.2f %%'%(o[a].mean(),100*np.exp([V[a,k,1149] for k in K]).mean()) for a in A})
    for x,y in(('T0','TA'),('T0','TW'),('T0','TD'),('T0','TX'),('TX','TD'),('TH','TD'),('TX','TH'),('TV','T0')): d=o[x]-o[y];print('  ',x,'-',y,'%+.2f [%.2f, %.2f]'%(d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))))
