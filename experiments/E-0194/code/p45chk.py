"""p45chk.py (host, post hoc): partner p45: rare events by token; and per eligible occurrence (exact p > .9), mean loss of log p for string closers by distance to the opening mark, puzzles, thinking"""
import re,sys,io,contextlib,numpy as np
from collections import Counter
s=open(__file__.replace('p45chk','look96')).read();exec(s[s.index('import json'):s.index('EV={}')])
Q=[k for k in SP if SP[k]['meta']['task']=='zebra'];TX={k:[T.decode([q]) for q in SP[k]['hist'][1:]] for k in SP}
for a in L:
    c=Counter()
    for k in Q:
        n=SP[k]['meta']['n_think'];e=Z['ZERO'][k][:n,0];d=e-Z[a][k][:n,0]
        for i in np.where((e>np.log(.9))&(d>2))[0]: c[TX[k][i]]+=1
    print(a,sum(c.values()),dict(c))
R=[]
for k in SP:
    n=SP[k]['meta']['n_think'];op=None;m=None
    for i,t in enumerate(TX[k][:n]):
        e=Z['ZERO'][k][i,0]
        for q in t:
            if q=='"': 
                if op is None: op=i
                else:
                    if e>np.log(.9) and i-op>=1: R.append(('quote',t in('.",','",'),i-op,k,i))
                    op=None
            if q=='\n': op=None
        if '$' in t:
            if m is None: m=i
            else:
                if e>np.log(.9) and i-m>=1: R.append(('dollar',False,i-m,k,i))
                m=None
        if '\n\n' in t: m=None
for f in('quote','dollar'):
    for two in((True,False) if f=='quote' else (False,)):
        for lo,hi in((1,16),(16,64),(64,4000)):
            I=[r for r in R if r[0]==f and r[1]==two and lo<=r[2]<hi]
            if I: print(f,'the two list tokens' if two else 'other tokens','distance %d-%d'%(lo,hi),'n',len(I),'mean loss, nat x 1000',{a:round(1000*float(np.mean([Z['ZERO'][k][i,0]-Z[a][k][i,0] for *_,k,i in I]))) for a in('D0r','F16','K56','Ra','H0r')},'events',{a:sum(Z['ZERO'][k][i,0]-Z[a][k][i,0]>2 for *_,k,i in I) for a in('D0r','F16','K56','Ra','H0r')})
