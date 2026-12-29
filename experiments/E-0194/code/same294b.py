"""same294b.py (after p141): X's AUTHENTIC queue (loop294.queue = sched179.solve) against the queue of the prices retaken at the reached plan, X's own increments kept down to the priced plan"""
import sys;sys.argv=[sys.argv[0],'d'];import loop294 as L,numpy as np
D=L.retaken('../prices293.npz');P=L.M.load('../prices293.npz');X=L.xtab();iw=np.array([L.IW[int(w)] for w in L.M.PS]);a=P['st'][0]+D[0];b=P['kv'][0]+D[1];G=(np.where(np.isfinite(a),a,D[0]),np.where(np.isfinite(b),b,D[1]))
Q={n:L.queue(*t) for n,t in(('X',X),('D',D),('G',G))};B=L.B;r=lambda t,p:t[0][np.arange(768),[L.IW[int(w)] for w in p[0]]].sum()+sum(t[1][i,3-w] for i,w in enumerate(p[1]) if w<4)
print('end',{n:q[1]-300 for n,q in Q.items()})
for t in L.TOK+(4052,):
    p={n:L.at(q[0],t) for n,q in Q.items()};f={n:B[4]-B[[L.IW[int(w)] for w in v[0]]] for n,v in p.items()};print(t,'state bytes freed alike',{n:round(np.minimum(f['X'],f[n]).sum()/f['X'].sum(),3) for n in 'DG'},'KV alike',{n:round((p[n][1]==p['X'][1]).mean(),2) for n in 'DG'})
J=lambda t,n,lo,hi:sum(128*r(t,L.at(Q[n][0],x)) for x in range(lo,hi,128))
for lo,hi,nm in((2260,4052,'a_mid to 3/4'),(4052,4500,'3/4 to the end')): print(nm,'forecast nats a text under the D prices',{n:round(J(D,n,lo,hi),2) for n in Q},'under X',{n:round(J(X,n,lo,hi),2) for n in Q})
