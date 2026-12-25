"""law94.py (host): step 94, frozen mismatch E per head from a mean law"""
import numpy as np,sys
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';C=A+'E-0191/out/coef/';m=np.clip(np.load(C+'RES16.npz')['mem'],1e-3,16384).astype(float);d=np.exp(-1/m);n=np.arange(8192)
def mis(a,b,c):
    e=np.clip(d+a+b*(d-1),0,1);o=np.zeros(d.shape)
    for i in np.ndindex(d.shape): r=d[i]**n;o[i]=((((1+c[i])*e[i]**n)-r)**2).sum()/(r*r).sum()
    return o
def old(a): return 1-np.exp(np.minimum(a,0)*m)
if __name__=='__main__':
    B=[(0,10),(10,40),(40,200),(200,1e9)]
    for a in sys.argv[1:] or('H0r','H0c','D0r','D0c','Ra','Rb','K56','F16'):
        z=np.load(C+a+'_lin.npz');E=mis(z['a'],z['b'],z['c']);e=np.clip(d+z['a']+z['b']*(d-1),0,1);print('%-4s mismatch %.1f | by memory %s | too long (d\' > d) heads %d share %.2f | old content lost %.1f | largest'%(a,E.sum(),[round(float(E[(m>=x)&(m<y)].sum()),1) for x,y in B],(e>d).sum(),E[e>d].sum()/E.sum(),old(z['a']).sum()),np.sort(E.ravel())[-4:].round(1).tolist())
