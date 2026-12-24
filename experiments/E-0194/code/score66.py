"""score66.py: step 66. Thinking closed by 4,096 generated tokens, exact state + laws HU, FU, FUm, FUr; frozen reading of plan.md; also by puzzle size (partner p24, report only)"""
import json,numpy as np
B='/SSD/actquant_rloop/E-0191/out/f/t66_';C=248069;V={};H={}
for a in('HU','FU','FUm','FUr'):
    V[a]={}
    for i in range(4):
        for r in map(json.loads,open(f'{B}{a}_{i}.jsonl')): g=r['gen'];V[a][r['group']]=100.*(C in g[:4096]);H[r['group']]=len(r['meta']['gold']['rows'])
    assert len(V[a])==546,(a,len(V[a]))
I=sorted(V['HU']);X={a:np.array([V[a][k] for k in I]) for a in V};h=np.array([H[k] for k in I]);rg=np.random.default_rng(0)
def c(d): j=rg.integers(0,len(d),(10000,len(d)));return d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))
q=lambda t:'%+.1f [%.1f, %.1f]'%t
for nm,m in(('all',h>0),('2-3 houses',h<=3),('4',h==4),('5-6',h>=5)): print(nm,int(m.sum()),' '.join('%s %.1f'%(a,X[a][m].mean()) for a in X),'| FU - HU',q(c((X['FU']-X['HU'])[m])),'| FUm - FU',q(c((X['FUm']-X['FU'])[m])),'| FUr - FU',q(c((X['FUr']-X['FU'])[m])))
g=c(X['FU']-X['HU']);gate=g[0]<=-4 and g[2]<0;m=c(X['FUm']-X['FU']);r=c(X['FUr']-X['FU']);half=-g[0]/2
M=m[0]>=half and m[1]>0;R=r[0]>=half and r[1]>0
print('GATE',gate,'| FROZEN:','the mean law does not carry the gap, no reading' if not gate else 'MIDDLE LAYERS' if M and r[0]<half else 'OTHER LAYERS' if R and m[0]<half else 'SPREAD')
