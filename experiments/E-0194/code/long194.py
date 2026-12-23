"""long194.py: does 'long-memory heads made short' order the exact-model arms? Per arm: heads with native memory > T0 writes that fall below 25 writes; overlap with the 22. Closed % from the scored files. CPU"""
import numpy as np
R='/SSD/actquant_rloop/work/rloop/experiments/E-0191/';C='/SSD/actquant_rloop/E-0191/out/coef/';L=lambda n:np.load(C+n+'_lin.npz')['a'];d,h=L('LDa'),L('LHa');s=(h<-.01)&~(d<-.01)
G=np.load(R+'calls/law_out/HX1017_ou.jsonl.gain.npz')['gram'].astype(float).sum(0);sh=np.clip(-G[...,0,1]/G[...,0,0],1e-4,None);t0=1/sh
CL=dict(LDa=44.0,LDo=44.5,LDp=44.0,LHa=49.8,LUa=58.2,LDf=56.2,LP0=41.0,LP1=41.0,L3=43.5)
for n,c in CL.items():
    a=np.minimum(L(n),0);t1=1/(sh-a);o=[]
    for T0 in(40,80,120): m=(t0>T0)&(t1<25);o.append((int(m.sum()),int((m&s).sum()),int(m[16:].sum())))
    print(n,'closed',c,'| long heads made short (all, of the 22, in layers 16-23) for native > 40, 80, 120 writes:',o,'| sum of log shortening, heads > 40:',round(float(np.log(t0/t1)[t0>40].sum()),1))
m=lambda n:(t0>80)&(1/(sh-np.minimum(L(n),0))<25)
for n in('LP0','LP1','LDa'): print(n,'long heads (> 80) made short:',[(int(i),int(j)) for i,j in zip(*np.where(m(n)))])
