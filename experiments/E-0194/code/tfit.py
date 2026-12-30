# the fast likelihood equals the written-out one
import sys;sys.argv=['x','la'];import time,numpy as np,fit294 as A,fit294b as B
V,I=B.load(['la']);ks=['X','N','la:m25','la:x03'];V2={a:V[a] for a in ks};pi=B.L.retaken('../prices293.npz')
B.minimize=A.minimize=lambda *a,**k:type('r',(),dict(fun=0.,x=a[1],nit=0))
b=B.Fit(V2,I,pi,[(150,60)]);a=A.Fit(V2,I,pi,[(150,60)]);g=np.random.default_rng(0)
for _ in range(3): x=b.x+.3*g.standard_normal(15);x[8:10]=0;print(a.nll(x),b.nll(x),abs(a.K/b.K-1).max())
