"""own416b.py (host, files only): the one look step 416's rule allows, after its output: is ORACLE's .78 a repeatable property of the text? .50 of 4K; judged by text i's LATE start alone; NEXT = its middle start alone, M10 / M25 = pool x own-past^w (w .10, .25; own past = early + middle), TASK = the other texts of its kind, ORACLE = the late start itself"""
src=open('own416.py').read();exec(src[:src.index('P0=pr(')])
import numpy as np
rid=[str(v) for z in [np.load(S.O+f'p164h_s0_{p}.npz') for p in S.P4.PARTS] for v in z['rids']];print(rid[:3],rid[-3:])
kind=np.array(['z' if 'zebra' in v.lower() or 'puzz' in v.lower() or '_z' in v.lower() else 'm' for v in rid]);print(dict(zip(*np.unique(kind,return_counts=True))))
w_=lambda a,b,w:tuple(u**(1-w)*(v*u.sum()/max(v.sum(),1e-30))**w for u,v in zip(a,b))
T=S.LIM['N4'];SU=S.PR.surv('N4',T);M=S.cap(.5,'N4',200);R={}
for i in range(32):
    r=np.array([j for j in range(32) if j!=i]);J=pr([i],[2]);pool=pr(r,[0,1,2]);own=pr([i],[0,1]);Q=dict(POOL=pool,NEXT=pr([i],[1]),OWNPAST=own,M10=w_(pool,own,.1),M25=w_(pool,own,.25),ORACLE=J)
    k=[j for j in r if kind[j]==kind[i]]
    if 3<len(k)<31: Q['TASK']=pr(k,[0,1,2])
    v={a:(S.rates(S.solve('Q',M,200,T,*q,m,0)[0],200,T,*J)*SU)[:,:4535].sum() for a,q in Q.items()}
    for a in v: R.setdefault(a,[]).append(np.log(v[a]/v['POOL']))
for a,v in R.items():
    if len(v)==32: print(a,ci(np.array(v)),'below 1:',int((np.array(v)<0).sum()))
    else: print(a,len(v),np.exp(np.mean(v)))
