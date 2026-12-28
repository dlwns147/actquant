"""cross197.py (host, no GPU), step 197b: do errors of units lowered TOGETHER add up as the additive price assumes? Same records (signed first-order effect S1r, 32 texts x 3 switches x 4 windows).
Set = heads lowered to one width (cheapest share by the mean price of the OTHER texts), KV 3 > 2 for the cheapest share. total = E(sum r)^2, additive = sum E r^2; ratio 1 = independent. Then held-out greedy with a covariance price against the additive one."""
import numpy as np,sys,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import sched179 as S
z=[np.load(S.O+f'p164h_s0_{p}.npz') for p in S.P4.PARTS];g=lambda k:np.concatenate([a[k] for a in z]).astype(float)
r=g('st_S1r').reshape(32,3,768,5,4);r=r-r[:,:,:,4:]
kv=g('kv_S1r');print('kv',kv.shape,'changes',z[0]['changes'].tolist(),'widths',z[0]['widths'],'roles',z[0]['roles'],'label',z[0]['label'],'parts',z[0]['parts'])
B=np.array(S.B,float);rg=np.random.default_rng(0);ix=rg.integers(0,32,(2000,32))
def ci(a,b):
    a=a.reshape(32,-1).sum(1);b=b.reshape(32,-1).sum(1);q=a[ix].sum(1)/b[ix].sum(1);return f'{a.sum()/b.sum():.2f} [{np.quantile(q,.025):.2f},{np.quantile(q,.975):.2f}]'
def KV(i): return kv[:,:,:,:,:,i,:].reshape(32,3,64,4)
C=[int(i) for i in range(5)]
for i in C: print('kv change',z[0]['changes'][i].tolist(),'total/additive',ci(KV(i).sum(2)**2,(KV(i)**2).sum(2)),'mean signed total',KV(i).sum(2).mean().round(3),'rms',np.sqrt((KV(i).sum(2)**2).mean()).round(3))
for k,wn in((3,6),(2,4),(1,3),(0,2)):
    x=r[:,:,:,k];p=(x**2).mean((0,1,3));o=np.argsort(p);out=[]
    for f in(.25,.5,.75,1):
        y=x[:,:,o[:int(768*f)]];out.append(f'{f}: '+ci(y.sum(2)**2,(y**2).sum(2)))
    t=x.sum(2);w=' '.join(ci(t[:,:,j]**2,(x[:,:,:,j]**2).sum(2)) for j in range(4))
    a=x.reshape(32,3,24,32,4);L=ci(a.sum(3)**2,(a**2).sum(3))
    print('state 8 >',wn,'total/additive by share',' | '.join(out),'| by window',w,'| inside layers',L,'| mean signed',t.mean().round(3),'rms',np.sqrt((t**2).mean()).round(3))
    for i in C: 
        K=KV(i).sum(2);c=2*t*K;print('   cross with KV',z[0]['changes'][i].tolist(),'2ab/(a2+b2)',ci(c,t**2+K**2),'corr',np.corrcoef(t.ravel(),K.ravel())[0,1].round(2))
