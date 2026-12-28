"""width238.py (host, no GPU): partner p115's cheap remedy, BEFORE any per-head replay: one multiplier a width on X's own price, fitted (log least squares, >= 0) on the nine known sets' replayed KL (step 235's texts), read on the eight unseen sets. Also one multiplier a width x depth quarter-third (layers 0-7, 8-15, 16-23). Rule set before running: unseen Spearman with the loss of right >= .8 AND with FK >= .8 = the cheap remedy is tested first in the queue; below = it is not width alone. Eight sets: weak evidence either way"""
import numpy as np
s=open('rival236.py').read();exec(s[s.index('import'):s.index("P['X, layers")])
from scipy.optimize import minimize
K=[a for a in A if a not in U];c={a:st[v[2],w[v[0]]] for a,v in sx.items()};y=np.log([F['FK'][a] for a in A]);loss=np.array([-t[a] for a in A])
def run(n,cell,lam):
    k=max(max(cell(a)) for a in A)+1;M=np.array([np.bincount(cell(a),c[a],k) for a in A]);i=[A.index(a) for a in K];j=[A.index(a) for a in U]
    f=lambda z:((np.log(M[i]@np.exp(z)+1e-9)-y[i])**2).sum()+lam*((z-z.mean())**2).sum();z=min((minimize(f,np.full(k,z0)) for z0 in(8,10)),key=lambda r:r.fun).x;p=np.log(M@np.exp(z)+1e-9)
    print(n,'log multipliers',z.round(1),'| known: rho FK %.2f loss %.2f | unseen: rho FK %.2f loss %.2f, rms log error %.2f (a constant: %.2f)'%(*[spearmanr(p[i],q[i])[0] for q in(y,loss)],*[spearmanr(p[j],q[j])[0] for q in(y,loss)],np.sqrt(((p[j]-y[j])**2).mean()),np.sqrt(((y[i].mean()-y[j])**2).mean())))
    print('  ',' '.join(f'{a}:{np.exp(p[A.index(a)]):.0f}/{F["FK"][a]:.0f}' for a in A))
W=lambda a:np.full(len(sx[a][2]),w[sx[a][0]])
for lam in(0,.05,.5): run(f'width (ridge {lam})',W,lam)
for lam in(.05,.5): run(f'width x depth (ridge {lam})',lambda a:W(a)*3+np.array(sx[a][2])//256,lam)
