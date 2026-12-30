"""slope294.py TAG [full]: round 2 of step 294. For each direction up (p) / down (m): slope = (J+ - J-) / 2, curvature = J+ + J- - 2 J_X, of the KL summed over tokens 1,536 to the reference row's own first cut (it gets one K head to 3 bit in its last block; full = to the end), relative to X, paired over texts; Holm over the directions; best step t = -slope / curvature (inside +-1) and its gain; the gain expected from noise alone is taken off by a split: step from one half of the texts, gain read on the other"""
import sys;A_=sys.argv[1:];T=A_[0];sys.argv=['x','0'];import fit294b as F,numpy as np
V,I=F.load([T]);G=sorted(V['X']);cut=lambda g:(lambda p,e:(p+e-1)//128*128-p)(*I['X',g][:2]) if 'full' not in A_ else None;s=lambda a:np.array([V[a][g][F.B0:cut(g)].sum() for g in G]);X=s('X');N=[a[:-1] for a in V if a not in 'RX' and a[-1]=='p'];P=np.array([s(a+'p') for a in N]);M=np.array([s(a+'m') for a in N]);n=len(G);print('windows end at',sorted({cut(g) for g in G},key=str),'texts',n,'X nats a text',X.mean().round(2))
b=np.random.default_rng(0).integers(0,n,(20000,n));q=lambda A,i:A[...,i].sum(-1)
def step(A,i):
    x=q(X,i);p,m=q(P,i)/x-1,q(M,i)/x-1;sl,c=(p-m)/2,p+m;t=np.where(c>.004,-sl/np.maximum(c,.004),-np.sign(sl));return sl,c,np.clip(t,-1,1)
al=np.arange(n);sl,c,t=step(0,al);B=(q(P,b)-q(M,b))/2/q(X,b);se=B.std(1);z=np.abs(sl)/se;o=np.argsort(-z);from math import erfc
pv=[erfc(v/2**.5) for v in z];print('direction     up / X   down / X   slope [95 %]            curvature  best step  gain   p')
for i in o: lo,hi=np.quantile(B[i],(.025,.975));print(f'{N[i]:14s} {q(P,al)[i]/X.sum():.3f}  {q(M,al)[i]/X.sum():.3f}   {sl[i]:+.4f} [{lo:+.4f}, {hi:+.4f}]  {c[i]:+.4f}   {t[i]:+.2f}   {sl[i]*t[i]+c[i]*t[i]**2/2:+.4f}  {pv[i]:.4f}')
print('Holm at 5 %:',[N[i] for r,i in enumerate(o) if all(pv[o[k]]<=.05/(len(N)-k) for k in range(r+1))])
g=np.random.default_rng(1);R=[]
for _ in range(400): w=g.permutation(n);a,h=w[:n//2],w[n//2:];_,_,u=step(0,a);s2,c2,_=step(0,h);R.append(u*s2+c2*u*u/2)
R=np.array(R);print('gain of the step taken from one half, read on the other (mean over 400 splits):');[print(f'  {N[i]:14s} {R[:,i].mean():+.4f}') for i in np.argsort(R.mean(0))[:6]]
