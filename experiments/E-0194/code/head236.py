"""head236.py (host): step 236a, which heads carry the damage at 4 and 3 bit; and a direct contrast free of the fit: among rows, partial correlation of log KL residual with one head being at exactly w"""
import numpy as np,sys
f=np.load('../fit236.npz');s=f['state'];Z=np.load('pack236.npz');st=Z['st'];qt=Z['qt']
for i,w in((1,4),(2,3),(3,2)):
    o=np.argsort(-s[:,i]);c=s[o,i].cumsum()/s[:,i].sum();print(w,'bit: share of the top 1 5 10 20 50 heads',c[[0,4,9,19,49]].round(2),'; top:',' '.join(f'L{h//32}h{h%32}q{qt[h]}:{s[h,i]:.0f}(X rank {int((st[:,i]>st[h,i]).sum())+1})' for h in o[:12]))
for l in range(24): print('layer',l,s[32*l:32*l+32].mean(0).round(2).tolist(),end=' |' if l%2==0 else '\n')
# per layer unconstrained: free price a width a layer, analytic gradient
C=Z['C'];y=Z['y'];g=Z['gi'];m=np.bincount(g);cen=lambda v:v-(np.bincount(g,v)/m)[g];S=C[:,:3072].reshape(-1,768,4).copy();N=S.copy();N[:,:,:-1]-=S[:,:,1:];k=C[:,3072:].reshape(-1,64,2)
from scipy.optimize import minimize
M=np.c_[N.reshape(-1,24,32,4).sum(2).reshape(-1,96),k[:,:,0].sum(1)-k[:,:,1].sum(1),k[:,:,1].sum(1)];yc=cen(y)
def fg(z,lam=.02):
    u=z[1:];q=np.exp(u);a=np.exp(z[0]);v=M@q+1;r=cen(a*np.log(v))-yc;d=cen(r);return (r*r).sum()+lam*((u-1)**2).sum(),np.r_[2*(d*a*np.log(v)).sum(),(M.T@(2*d*a/v))*q+2*lam*(u-1)]
o=minimize(fg,np.r_[-.1,np.ones(98)],jac=True,method='L-BFGS-B',options=dict(maxiter=3000));p=np.exp(o.x[1:97]).reshape(24,4);print('free a layer (power %.2f, rms %.3f)'%(np.exp(o.x[0]),np.sqrt(((cen(np.exp(o.x[0])*np.log(M@np.exp(o.x[1:])+1))-yc)**2).mean())));print('\n'.join(f'L{l} '+' '.join(f'{v:8.2f}' for v in p[l]) for l in range(24)))
