"""task212.py: right % by a common deadline (new tokens), by task, every arm on file; paired against X .50. Post hoc, 12-28 15:5x"""
import json,os,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179';g=np.random.default_rng(0)
L=lambda n:json.load(open(D+n+'.json'))['rows'] if os.path.exists(D+n+'.json') else None
P={}
for c,T in(('a',(2560,4300)),('b',(6144,9216,11000)),('c',(12288,16384,22200))):
    A={r+a:L(c+r+a) for r in('50','60','70','80') for a in 'XOZVTNGS'};A={k:v for k,v in A.items() if v};X=A['50X']
    for t in('math','zebra'):
        J=sorted({i[:-2] for i in X if X[i]['task'].startswith(t)});I=g.integers(0,len(J),(5000,len(J)))
        for dl in T:
            f=lambda V:np.array([sum(V[j+s]['right'] and V[j+s]['n']<=dl for s in('#1','#2'))*50 for j in J]);x=f(X);o=[]
            for k,V in A.items():
                if set(V)!=set(X): continue
                z=f(V)-x;q=z[I].mean(1);P[t,c,k,dl]=(z,);o.append(f'{k} {f(V).mean():.0f}({z.mean():+.0f} [{np.percentile(q,2.5):.0f},{np.percentile(q,97.5):.0f}])')
            print(dict(a='N4',b='N8',c='N16')[c],t,len(J),'items by',dl,'|',' '.join(o))
print('POOLED over lengths at the last deadline, items weighed alike')
for k in('60X','60N','50N','50Z','60Z','50O','60O','50V'):
    for t in('math','zebra'):
        z=[P[t,c,k,dl][0] for c,dl in(('a',4300),('b',11000),('c',22200)) if (t,c,k,dl) in P]
        if z: z=np.concatenate(z);q=z[g.integers(0,len(z),(10000,len(z)))].mean(1);print(k,t,len(z),f'{z.mean():+.1f} [{np.percentile(q,2.5):.1f}, {np.percentile(q,97.5):.1f}]')
