"""pr294d.py: round 2 of step 294 = direct search by measured queues. 19 broad directions of X's price table, each a step up and down (antithetic), so that the measured difference is the slope of the KL at X and the mean of the two its curvature: -> ../pr294d.npz (X + 38 queues, every one on all 16 texts)"""
import sys;sys.argv=[sys.argv[0],'d'];import loop294 as L,mk243 as Y,numpy as np
X=L.xtab();e=1e-12;n=np.asarray(Y.N[0],float);v=np.asarray(Y.N[1],float);N=(np.maximum(n,e),np.c_[v[:,0],v[:,0]+v[:,1]]);l2=np.log(2);slow=np.zeros(768,bool);slow[np.load('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/sets220.npz')['slow162'].astype(int)]=1
ls=np.log(np.maximum(X[0],e));lk=np.log(np.maximum(X[1],e));Z0=lambda:(np.zeros((768,5)),np.zeros((64,2)));lay=np.arange(768)//32;kl=np.arange(64)%32//4;V=np.arange(64)>=32;D=[]
def d(name,s=None,k=None): a,b=Z0();a+=0 if s is None else s;b+=0 if k is None else k;D.append((name,a,b))
for j,w in enumerate(L.W[:4]): d(f's{w}',l2*(np.arange(5)==j)[None])
d('sall',l2);d('sslow',l2*slow[:,None])
for i,a in enumerate(('early','mid','late')): d('s'+a,l2*(lay//8==i)[:,None])
R=Y.S and L.retaken('../prices293.npz');pc=lambda x,s:np.clip(x,-s,s)
for j,w in enumerate((3,2)): d(f'K{w}',None,l2*(~V[:,None]&(np.arange(2)==j)[None]));d(f'V{w}',None,l2*(V[:,None]&(np.arange(2)==j)[None]))
d('klate',None,l2*(kl>=4)[:,None]);d('KvsV',None,l2/2*np.where(V,-1,1)[:,None])
c=lambda x:x-np.median(x,0);d('sexp',.3*pc(c(ls),4)*(np.arange(5)<4));d('kexp',None,.3*pc(c(lk),4))
dn,dk=np.log(N[0])-ls,np.log(np.maximum(N[1],e))-lk;m0=np.median(np.r_[dn[:,:4][X[0][:,:4]>1e-11],dk.ravel()]);print('N units off by',m0);d('N',.4*pc(dn-m0,3)*(np.arange(5)<4),.4*pc(dk-m0,3))
d('retaken',pc(np.log(np.maximum(R[0],e))-ls,2)*(np.arange(5)<4),pc(np.log(np.maximum(R[1],e))-lk,2))
assert len(D)==19,len(D);fix=lambda s,k:(np.where(np.arange(5)[None]==4,0,s),np.maximum.accumulate(k,1));Q=[('X',X)]
for a,s,k in D:
    for g,t in((1,'p'),(-1,'m')): Q.append((a+t,fix(X[0]*np.exp(g*s),X[1]*np.exp(g*k))))
r0,e0=L.queue(*X);B=np.array(L.S.B,float)
for a,t in Q[1:]:
    r,e1=L.queue(*t);u=[np.abs(B[r[max(x for x in r if x<=n)][0]]-B[r0[max(x for x in r0 if x<=n)][0]]).sum()/1e6+4096*18*np.abs(r[max(x for x in r if x<=n)][1]-r0[max(x for x in r0 if x<=n)][1]).sum()/1e6 for n in(2100,3100,4100)];print(f'{a:10s} end {e1} against {e0}; bytes placed otherwise, MB at 2100 / 3100 / 4100',np.round(u,2))
np.savez('../pr294d.npz',names=[q[0] for q in Q],st=np.array([q[1][0] for q in Q]),kv=np.array([q[1][1] for q in Q]),sets=[-1]*len(Q),lo=0,hi=16)
