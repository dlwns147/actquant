"""surv65c.py: development items, does the compensation speed the thinking of every map? closing times of all stored full plans; differences paired by item"""
import json,glob,os,numpy as np
B='/SSD/actquant_rloop/E-0194/b/';C=248069;V={}
def rd(a):
    V[a]={}
    for f in sorted(glob.glob(f'{B}{a}_0[0-7].jsonl')):
        for r in map(json.loads,open(f)): g=r['gen'];V[a][r['meta']['item']]=(r['meta']['task'],g.index(C) if C in g else 10**9)
for a in('RSR2','HC','HC2','F0','F1','F1u','F1u2','F3','A2u','A2u2','C9u','D9u','DB7u','DB7v','DBX','DBX2','D22'): rd(a)
I=sorted(k for k in V['HC'] if V['HC'][k][0]=='zebra');M=sorted(k for k in V['HC'] if V['HC'][k][0]=='math');rg=np.random.default_rng(0);X={}
for a in V:
    if not all(k in V[a] for k in I+M): print(a,'incomplete',len(V[a]));continue
    X[a]={(t,L):np.array([V[a][k][1]<=L for k in J])*100. for t,J in(('z',I),('m',M)) for L in(2048,4096,6144,8192,16384)}
    print('%-5s puzzles by 2K 4K 6K 8K 16K:'%a,' '.join('%5.1f'%X[a]['z',L].mean() for L in(2048,4096,6144,8192,16384)),'| maths 4K 8K 16K:',' '.join('%5.1f'%X[a]['m',L].mean() for L in(4096,8192,16384)))
def d(a,b,L=4096,t='z'):
    y=np.mean([X[q][t,L] for q in a],0)-np.mean([X[q][t,L] for q in b],0);j=rg.integers(0,len(y),(5000,len(y)));return y,'%+.1f [%.1f, %.1f]'%(y.mean(),*np.percentile(y[j].mean(1),(2.5,97.5)))
for L in(4096,6144,8192):
    a,s=d(('HC','HC2'),('RSR2',),L);b,t=d(('F1u','F1u2'),('F1',),L);y=a-b;j=rg.integers(0,len(y),(5000,len(y)))
    print(f'puzzles by {L}: compensation on HX widths',s,'| on F1',t,'| interaction %+.1f [%.1f, %.1f]'%(y.mean(),*np.percentile(y[j].mean(1),(2.5,97.5))),'| uncompensated F1 - HX',d(('F1',),('RSR2',),L)[1])
