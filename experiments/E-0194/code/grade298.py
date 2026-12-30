"""grade298.py: X5 / X of the KL summed over tokens (step 298b): clean window (to the reference's own first cut) = the frozen reading, and to the end, told; over all tokens from the first and from half of the state's freeing on"""
import sys;sys.argv=['x','0'];import fit294b as F,numpy as np
V,I=F.load(['lf']);G=sorted(V['X']);b=np.random.default_rng(0).integers(0,len(G),(20000,len(G)));cut=lambda g:(lambda p,e:(p+e-1)//128*128-p)(*I['X',g][:2])
for n,a,e in(('clean, from 1,536 (frozen)',F.B0,cut),('to the end, from 1,536',F.B0,lambda g:None),('clean, last 1,024 tokens',None,cut),('to the end, last 512',-512,lambda g:None)):
    s=lambda q:np.array([V[q][g][(a if a is not None else cut(g)-1024):e(g)].sum() for g in G]);x,y=s('X'),s('lf:X5');r=y[b].sum(1)/x[b].sum(1);print(f'{n:30s} texts {len(G)} X {x.mean():.2f} nats X5 / X {y.sum()/x.sum():.3f} [{np.quantile(r,.025):.3f}, {np.quantile(r,.975):.3f}]')
