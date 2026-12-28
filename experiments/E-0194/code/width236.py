"""width236.py (host): step 236a without the 'narrower costs more' constraint: one free price a width (x layer third), non-cumulative counts, same power link; is 4 bit really as dear as 3?"""
import numpy as np;from scipy.optimize import minimize
Z=np.load('pack236.npz');C=Z['C'];y=Z['y'];g=Z['gi'];m=np.bincount(g);cen=lambda v:v-(np.bincount(g,v)/m)[g];S=C[:,:3072].reshape(-1,768,4);N=S.copy();N[:,:,:-1]-=S[:,:,1:];k=C[:,3072:].reshape(-1,64,2)
def run(M,n):
    f=lambda z:((cen(np.exp(z[0])*np.log(M@np.exp(z[1:])+1e-3))-cen(y))**2).sum();o=minimize(f,np.r_[-.3,np.zeros(M.shape[1])],method='L-BFGS-B',bounds=[(-2,1)]+[(-12,12)]*M.shape[1]);return np.exp(o.x)
K=np.c_[k[:,:,0].sum(1)-k[:,:,1].sum(1),k[:,:,1].sum(1)];M=np.c_[N.sum(1),K];r=run(M,0);print('power %.2f; price a head at 6 4 3 2 bit'%r[0],(r[1:5]).round(3),'KV unit 3, 2',r[5:].round(3))
B=[]
for b in range(200): pass
rg=np.random.default_rng(0);T=m.size
for b in range(40):
    i=np.concatenate([np.where(g==q)[0] for q in rg.integers(0,T,T)]);y0,g0,m0=y,g,m;gg=np.repeat(np.arange(T),0)
    q=rg.integers(0,T,T);i=np.concatenate([np.where(g0==a)[0] for a in q]);g=np.concatenate([np.full((g0==a).sum(),n) for n,a in enumerate(q)]);y=y0[i];m=np.bincount(g);B.append(run(M[i],0));y,g,m=y0,g0,m0
B=np.array(B);print('4 bit / 3 bit: %.2f [%.2f, %.2f]; 6 / 4: %.3f [%.3f, %.3f]; 2 / 3: %.2f [%.2f, %.2f]'%tuple(v for a,b in((2,3),(1,2),(4,3)) for v in(r[a]/r[b],*np.quantile(B[:,a]/B[:,b],(.025,.975)))))
M=np.c_[np.concatenate([N[:,a:a+256].sum(1) for a in(0,256,512)],1),K];r=run(M,0);print('layers 0-7, 8-15, 16-23 x 6 4 3 2:',r[1:13].reshape(3,4).round(3).tolist())
