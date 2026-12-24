"""surv65b.py: surv65's closing times on the development items (88 maths, 546 puzzles), two seeds each: HC against F1u"""
import json,numpy as np
B='/SSD/actquant_rloop/E-0194/b/';C=248069;V={}
for a in('HC','HC2','F1u','F1u2'):
    V[a]={}
    for k in range(8):
        for r in map(json.loads,open(f'{B}{a}_0{k}.jsonl')):
            g=r['gen'];V[a][r['meta']['item']]=(r['meta']['task'],g.index(C) if C in g else 10**9)
print({a:len(v) for a,v in V.items()});I=sorted(set.intersection(*map(set,V.values())));rg=np.random.default_rng(0)
for t,Ls in(('zebra',(2048,4096,6144,8192,10240,14336,16384)),('math',(4096,8192,10240,14336,16384))):
    J=[i for i in I if V['HC'][i][0]==t];j=rg.integers(0,len(J),(5000,len(J)));print('##',t,len(J))
    for L in Ls:
        x={a:np.array([V[a][i][1]<=L for i in J])*100. for a in V};d=(x['F1u']+x['F1u2']-x['HC']-x['HC2'])/2;print(f'  by {L:5d}',' '.join('%s %.1f'%(a,x[a].mean()) for a in x),'| F1u - HC %+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))))
