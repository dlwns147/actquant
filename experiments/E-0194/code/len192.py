"""len192.py (host): step 192, rule in log.md 12-28. Written length T (cut at 8,192) and right answers of five state plans of equal bytes; loaders of score132b.py"""
import os,itertools,numpy as np
s=open(os.path.dirname(os.path.abspath(__file__))+'/score132b.py').read();exec(s[:s.index('one=lambda')])
N=list(P);T={n:np.array([min(P[n][k][1],8192) for k in I0],float) for n in N};E={n:np.array([not P[n][k][2] and P[n][k][1]<=8192 for k in I0]) for n in N};R={n:np.array([P[n][k][0] for k in I0])&E[n] for n in N}
W=np.array([max(w[k] for w in wh) for k in I0]);rg=np.random.default_rng(0);J=rg.integers(0,len(I0),(10000,len(I0)))
for n in N: print('%-5s T %5.0f  ended %.1f  right %.1f  right of ended %.1f  T of ended %5.0f'%(n,T[n].mean(),100*E[n].mean(),100*R[n].mean(),100*R[n][E[n]].mean(),T[n][E[n]].mean()))
print('original (longer of two runs) T %.0f ended by 8,192 %.1f'%(np.minimum(W,8192).mean(),100*(W<=8192).mean()))
for x,y in itertools.combinations(N,2):
    d=T[x]-T[y];lo,hi=np.percentile(d[J].mean(1),(.25,99.75));r=100.*R[x]-100.*R[y];b=E[x]&E[y];db=d[b]
    q=np.percentile(db[rg.integers(0,b.sum(),(10000,b.sum()))].mean(1),(2.5,97.5))
    print('%-5s-%-5s dT %+5.0f [%+5.0f,%+5.0f] | right %+5.1f, of it not ended %+5.1f | both ended %d: dT %+5.0f [%+.0f,%+.0f] | KV at 2 bit %+.2f MB'%(x,y,d.mean(),lo,hi,r.mean(),r[~b].sum()/len(I0),b.sum(),db.mean(),*q,d.mean()*4608/1e6))
