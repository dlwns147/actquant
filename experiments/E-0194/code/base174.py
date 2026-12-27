"""base174.py CLASS: table of the user's baselines against our arm R on the same 400 texts (items resampled 10,000 times). Arms not complete are named, not read"""
import sys,readmain164 as Q,numpy as np
c=sys.argv[1];N=dict(R='R ours',SG='GGA+PW static split (state DB7 widths, KV all 2 bit)',P8='PM-KVQ 4>3>2, state 8 bit',U8='2611.38968 on our menu: state 8, KV 2',P='PM-KVQ 16>8>4>2, low state',K='KV only, ours',JK='hand order')
D=dict(R=f'd64{c}R',SG=f'd66{c}SG',P8=f'd72{c}P8',U8=f'd66{c}U8',P=f'd40{c}P',K=f'd40{c}K',JK=f'd44{c}JK');A={}
for k,n in D.items():
    try: x=Q.load(n,c);x=x[0] if isinstance(x,tuple) and x[0] else x
    except Exception as e: x=repr(e)[:80]
    if isinstance(x,dict) and len(x)==400: A[k]=x
    else: print(k,'not complete:',x if isinstance(x,str) else len(x))
G=sorted({i.split('#')[0] for i in A['P']});W=np.random.default_rng(1).integers(0,len(G),(10000,len(G)));V={k:100*np.array([np.mean([a[i][0] for i in a if i.split('#')[0]==g]) for g in G]) for k,a in A.items()}
for k in A: x=list(A[k].values());d=(V['R']-V[k]) if 'R' in V else V[k]*0;print(f'{N[k]:52} right {V[k].mean():.1f} ended {100*np.mean([y[1] for y in x]):.1f} mean tokens {np.mean([y[2] for y in x]):.0f} | R - it {d.mean():+.1f} [{np.percentile(d[W].mean(1),2.5):.1f}, {np.percentile(d[W].mean(1),97.5):.1f}]')
