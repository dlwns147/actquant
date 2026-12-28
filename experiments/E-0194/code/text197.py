"""text197.py (host, no GPU), step 197: is there anything for a TEXT-OWN price of a state head to win?
Records of ramp196.py: 32 texts x 3 switch points x 768 heads x widths x windows, signed first-order effect. For a held switch point of a text:
shared = mean of the 31 other texts; own = shared times (1-l) + l x the same text's OTHER two switch points; oracle = the held record itself (over-optimistic).
Damage of lowering 8 bit > w under a byte budget (greedy, one lower width at a time), charged on the held record. l fixed in advance: .1 .25 .5"""
import numpy as np,sys,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import sched179 as S
z=[np.load(S.O+f'p164h_s0_{p}.npz') for p in S.P4.PARTS];TW=np.array([64,192,768,1024.])
print({k:z[0][k].shape for k in z[0].files})
r=np.concatenate([a['st_S1r'] for a in z]).astype(float).reshape(32,3,768,5,4)
d=(r**2/2/TW*TW).sum(-1)/TW.sum()       # text, switch, head, width
B=np.array(S.B,float);m=d.mean((0,1));tot=m.sum(0);print('mean by width',tot.round(5))
rg=np.random.default_rng(0)
from scipy.stats import spearmanr
for k,wn in((3,'6'),(2,'4'),(1,'3'),(0,'2')):
    x=np.maximum(d[...,k]-d[...,4],0)
    for fr in(.25,.5,.75):
        n=int(768*fr);R={}
        for t in range(32):
            sh=x[np.arange(32)!=t].mean((0,1))
            for s in range(3):
                h=x[t,s];ow=x[t,[i for i in range(3) if i!=s]].mean(0)
                P={'shared':sh,'oracle':h,**{f'own{l}':(1-l)*sh+l*ow for l in(.1,.25,.5)}}
                for a,p in P.items(): R.setdefault(a,np.zeros((32,3)))[t,s]=h[np.argsort(p)[:n]].sum()
        b=R['shared'].mean(1);o=[]
        ix=rg.integers(0,32,(2000,32))
        for a in R:
            if a=='shared':continue
            y=R[a].mean(1);q=y[ix].sum(1)/b[ix].sum(1);o.append(f'{a} {y.sum()/b.sum():.3f} [{np.quantile(q,.025):.3f},{np.quantile(q,.975):.3f}]')
        print('8 >',wn,'lowered share',fr,'damage / shared:',' '.join(o))
    lx=np.log(x+1e-12);print('  variance of log damage: head',lx.mean((0,1)).var().round(2),'text x head',(lx.mean(1)-lx.mean((0,1))-lx.mean((1,2))[:,None]+lx.mean()).var().round(2),'one record',(lx-lx.mean(1,keepdims=True)).var().round(2))
