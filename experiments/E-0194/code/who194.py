"""who194.py: the 22 HX-only heads one by one, and memory length with / without the loss, against DB7's 84 and the heads no plan lets forget. CPU, no accuracy"""
import numpy as np
R='/SSD/actquant_rloop/work/rloop/experiments/E-0191/';C='/SSD/actquant_rloop/E-0191/out/coef/';d,h=(np.load(C+n+'_lin.npz')['a'] for n in('LDa','LHa'));f,g=d<-.01,h<-.01;S={'22':g&~f,'84':f&~g,'399':f&g,'none':~f&~g}
G=np.load(R+'calls/law_out/HX1017_ou.jsonl.gain.npz')['gram'].astype(float).sum(0);sh=-G[...,0,1]/G[...,0,0];sz=np.sqrt(G[...,0,0]);ch=np.sqrt(G[...,1,1]/G[...,0,0]);a={'22':h,'84':d,'399':h,'none':h}
t0=1/np.clip(sh,1e-4,None)
for k,m in S.items():
    t1=1/(np.clip(sh,1e-4,None)-np.minimum(a[k],0));print(k,m.sum(),'memory (writes) native',np.percentile(t0[m],[10,25,50,75,90]).round(0).tolist(),'with the loss',np.percentile(t1[m],[25,50,75]).round(0).tolist(),'| times shorter',np.percentile((t0/t1)[m],[25,50,75]).round(1).tolist(),'| size',np.percentile(sz[m],[25,50,75]).round(1).tolist(),'| layers',{int(l):int(c) for l,c in enumerate(m.sum(1)) if c})
rk=lambda q:q.ravel().argsort().argsort().reshape(q.shape)/767
print('head | loss | memory native -> with loss | rank of memory in all 768 | size | change per write')
for l,x in zip(*np.where(S['22'])): print((int(l),int(x)),h[l,x].round(3),round(float(t0[l,x])),'->',round(float(1/(max(sh[l,x],1e-4)-h[l,x]))),'|',rk(t0)[l,x].round(2),'|',sz[l,x].round(1),'|',ch[l,x].round(3))
long=(t0>40);print('heads with native memory > 40 writes',long.sum(),{k:int((long&m).sum()) for k,m in S.items()})
