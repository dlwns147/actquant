"""read317h.py (host): step 317 d by the frozen rules of mk317h.py; KL m nats a token, 16 texts not priced at periods 1, 2, 4; paired bootstrap"""
import numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/m294_c18_%s.npz'
Z=[np.load(D%p) for p in('16-20','20-24','24-28','28-32')];kl=np.concatenate([z['kl'][:,0] for z in Z])/2.048;nm=[str(x) for x in Z[0]['names']];assert kl.shape==(16,len(nm)) and np.isfinite(kl).all()
V={n:kl[:,i] for i,n in enumerate(nm)};I=np.random.default_rng(0).integers(0,16,(20000,16));C=['N4_50','N8_50','N4_60'];o={}
def r(a,b): return a.mean()/b.mean(),*np.quantile(a[I].mean(1)/b[I].mean(1),[.025,.975])
for n in nm: print(f'{n:26s}{V[n].mean():8.2f}')
for c in C:
    g=lambda a,t=('mid','end'):sum(V[n] for n in nm if n.startswith(c) and n.split()[1] in t and n.endswith(' '+a))
    for a,b in(('pair','G'),('S','G'),('pair','S'),('P1+','G'),('P1+','pair')):
        o[c,a,b]=r(g(a),g(b));print(c,f'{a} / {b}: %.3f [%.3f, %.3f]'%o[c,a,b],'| mid %.3f end %.3f'%(r(g(a,('mid',)),g(b,('mid',)))[0],r(g(a,('end',)),g(b,('end',)))[0]))
x=lambda c:o[c,'pair','G'];print('GO' if all(x(c)[0]<=.92 and x(c)[2]<1 for c in C[:2]) and x('N4_60')[0]<=1.02 else 'NO GO');print('SCORE' if any(o[c,'pair','S'][2]<1 for c in C[:2]) else 'NO SCORE: the gain is the plain swap')
