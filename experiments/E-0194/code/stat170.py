"""stat170.py (host): the FIXED split of the cap at the last token between state heads (2 3 4 6 8 bit, GGA+PW's price = sum of squares) and KV units (one head's K or V, or a whole layer's), 2 3 4 bit: least total price that fits. Bytes: state head w: 256 w x 8 + 256 (+768 at 2 bit), queue 1,622,112; KV block 128 tokens; exact window apart"""
import numpy as np,price164 as P4,refit164 as Q
from scipy.optimize import milp,LinearConstraint,Bounds
Wd=[2,3,4,6,8];aw,_=P4.widths();_,kv,_=Q.prices(False);sb=np.array([2048*b+256+(1024 if b==2 else 256) for b in Wd],float);Qb=8*264*768+96
B={4:1114112,3:851968,2:598016}
import mk164 as M4
U=M4.UB4 if hasattr(M4,'UB4') else None
for name,H,p in(('N4',5120,150),('N8',12288,150),('N16',24576,150)):
    nb=(p+H-128)//128-0;nb=max(0,(p+H)//128-1);cap=6998368+598016*nb
    for unit in('one KV head','a whole layer (K or V)'):
        kp=np.zeros((64,3));kp[:,1]=kv[:,0];kp[:,2]=kv[:,0]+kv[:,1];kb=np.array([[U[w][i] for w in(4,3,2)] for i in range(64)],float)*nb
        if unit[0]=='a': kp=kp.reshape(16,4,3).sum(1);kb=kb.reshape(16,4,3).sum(1)
        n=len(kp);c=np.r_[aw.ravel(),kp.ravel()];b=np.r_[np.tile(sb,768),kb.ravel()];N=768+n;A=np.zeros((N,len(c)))
        for i in range(768): A[i,5*i:5*i+5]=1
        for i in range(n): A[768+i,3840+3*i:3843+3*i]=1
        r=milp(c,integrality=np.ones(len(c)),bounds=Bounds(0,1),constraints=[LinearConstraint(A,1,1),LinearConstraint(b[None],0,cap-Qb)],options=dict(time_limit=15,mip_rel_gap=1e-3));x=r.x.round()
        sw=(x[:3840].reshape(768,5)*Wd).sum(1);k=(x[3840:].reshape(n,3)*[4,3,2]).sum(1);print(name,unit,'| state mean %.2f bit (%.2f MB with queue), heads at 2 3 4 6 8:'%(sw.mean(),(b[:3840]@x[:3840]+Qb)/1e6),[int((sw==w).sum()) for w in Wd],'| KV mean %.3f bit, units above 2:'%k.mean(),int((k>2).sum()),'of',n,'| price: all KV 2 bit',end=' ')
        z=LinearConstraint(b[None,:3840],0,cap-Qb-kb[:,2].sum());y=milp(aw.ravel(),integrality=np.ones(3840),bounds=Bounds(0,1),constraints=[LinearConstraint(A[:768,:3840],1,1),z],options=dict(time_limit=15,mip_rel_gap=1e-3));print('%.4f, best split %.4f (per 1,000 tokens, nats)'%(1e3*(y.fun+kp[:,2].sum()),1e3*r.fun),flush=True)
