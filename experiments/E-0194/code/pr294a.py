"""pr294a.py: price tables of the first gradual round: X, N (step 243), their geometric mixes, and lognormal draws around X and around the half mix"""
import sys;sys.argv=[sys.argv[0],'d'];import loop294 as L,mk243 as Y,numpy as np
X=L.xtab();n=np.asarray(Y.N[0],float);v=np.asarray(Y.N[1],float);N=(np.maximum(n,1e-12),np.c_[v[:,0],v[:,0]+v[:,1]]);g=np.random.default_rng(2941);e=1e-12
mix=lambda l:tuple(np.exp((1-l)*np.log(np.maximum(a,e))+l*np.log(np.maximum(b,e))) for a,b in zip(X,N));fix=lambda t:(np.where(np.arange(5)[None]==4,0,t[0]),np.maximum.accumulate(t[1],1))
dr=lambda t,s,w:tuple(a*np.exp(s*g.standard_normal((len(a),1))+w*g.standard_normal(a.shape)) for a in t)
Q=[('X',X,-1),('N',N,-1)]+[(f'm{int(100*l)}',mix(l),-1) for l in(.25,.5,.75)]
for h in(0,1): Q+=[(f'x{h}{i}',dr(X,.5,.3),h) for i in range(10)]+[(f'h{h}{i}',dr(mix(.5),.5,.3),h) for i in range(9)]
Q=[(a,fix(t),h) for a,t,h in Q];np.savez('../pr294a.npz',names=[q[0] for q in Q],st=np.array([q[1][0] for q in Q]),kv=np.array([q[1][1] for q in Q]),sets=[q[2] for q in Q],lo=0,hi=16)
r=L.queue(*Q[1][1]);E,_=Y.plan('N',.5,'N4',300);s=np.full(768,8);k=np.full(64,4)
for a,q,i,w in E:
    if a<=300+3796: (s if q=='s' else k)[i]=w
a=L.at(r[0],3796);print('N rebuilt: state',(a[0]==s).mean(),'KV',(a[1]==k).mean())
