"""read299.py: step 299, frozen rule of log 12-30 13:5x. KL m nats a token, 8 texts, paired bootstrap."""
import numpy as np,glob
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/m294_c4_%s.npz'
Z=[np.load(D%p) for p in('0-2','2-4','4-6','6-8')];kl=np.concatenate([z['kl'][:,0] for z in Z])/2.048;nm=[str(x) for x in Z[0]['names']];assert kl.shape==(8,len(nm)) and np.isfinite(kl).all()
V={n:kl[:,i] for i,n in enumerate(nm)};I=np.random.default_rng(0).integers(0,8,(20000,8))
def r(a,b): q=V[a][I].mean(1)/V[b][I].mean(1);return V[a].mean()/V[b].mean(),*np.quantile(q,[.025,.975])
for n in nm: print(f'{n:22s} {V[n].mean():7.2f}'+('' if n.endswith('each') else '   /each %.3f [%.3f, %.3f]'%r(n,n.rsplit(' ',1)[0]+' each')))
for w in('fill','mix'):
    a=r(f'4436 state only {w}','4436 state only each');b=r(f'4436 {w}','4436 each');c=r(f'3284 {w}','3284 each');print(w,'GO' if a[0]<=.85 and b[0]<=.9 and c[0]<=.9 and max(a[2],b[2],c[2])<1 else 'DEAD')
