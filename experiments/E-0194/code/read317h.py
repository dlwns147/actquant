"""read317h.py (host): step 317 d by the frozen rules of mk317h.py; KL m nats a token, 16 texts not priced at periods 1, 2, 4; paired bootstrap"""
import numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/m294_c18_%s.npz'
Z=[np.load(D%p) for p in('16-20','20-24','24-28','28-32')];kl=np.concatenate([z['kl'][:,0] for z in Z])/2.048;nm=[str(x) for x in Z[0]['names']];assert kl.shape==(16,len(nm)) and np.isfinite(kl).all()
V={n:kl[:,i] for i,n in enumerate(nm)}
Y=[np.load(D.replace('c18','c20')%p) for p in('16-20','20-24','24-28','28-32')];k2=np.concatenate([z['kl'][:,0] for z in Y])/2.048;assert k2.shape[0]==16 and all((a['rids']==b['rids']).all() for a,b in zip(Z,Y) if 'rids' in a.files);n2=[str(x) for x in Y[0]['names']];V.update({n:k2[:,i] for i,n in enumerate(n2)});nm+=n2      # control C (mk317c.py)
for tag in('c21',):      # C2, S2 (mk317c2.py, p157)
    X=[np.load(D.replace('c18',tag)%p) for p in('16-20','20-24','24-28','28-32')];kx=np.concatenate([z['kl'][:,0] for z in X])/2.048;assert kx.shape[0]==16 and np.isfinite(kx).all() and all((a['rids']==b['rids']).all() for a,b in zip(Z,X) if 'rids' in a.files);nx=[str(x) for x in X[0]['names']];V.update({n:kx[:,i] for i,n in enumerate(nx)});nm+=nx
I=np.random.default_rng(0).integers(0,16,(20000,16));C=['N4_50','N8_50','N4_60'];o={}
def r(a,b): return a.mean()/b.mean(),*np.quantile(a[I].mean(1)/b[I].mean(1),[.025,.975])
for n in nm: print(f'{n:26s}{V[n].mean():8.2f}')
for c in C:
    g=lambda a,t=('mid','end'):sum(V[n] for n in nm if n.startswith(c) and n.split()[1] in t and n.endswith(' '+a))
    for a,b in(('pair','G'),('S','G'),('pair','S'),('P1+','G'),('P1+','S'),('C','G'),('C','P1+'),('P1+','pair'),('C2','G'),('C2','P1+'),('S2','G'),('S2','P1+'),('P1+','S2')):
        o[c,a,b]=r(g(a),g(b));print(c,f'{a} / {b}: %.3f [%.3f, %.3f]'%o[c,a,b],'| mid %.3f end %.3f'%(r(g(a,('mid',)),g(b,('mid',)))[0],r(g(a,('end',)),g(b,('end',)))[0]))
# 12-30 21:57, before any output: period 1 is NOT VALID (sched317.txt), so the judged arm is P1+ (at least one slot); 'pair' with 0 slots is told beside
x=lambda c:o[c,'P1+','G'];print('GO' if all(x(c)[0]<=.92 and x(c)[2]<1 for c in C[:2]) and x('N4_60')[0]<=1.02 else 'NO GO');print('SCORE' if any(o[c,'P1+','S'][2]<1 for c in C[:2]) else 'NO SCORE: the gain is the plain swap')

c_=[o[c,'C2','P1+'] for c in C[:2]];print('C:', 'HEAD PRICES EARN IT' if any(x[1]>1 for x in c_) and all(x[2]>=1 for x in c_) else 'TAKE C' if all(x[0]<=1.02 for x in c_) else 'OPEN')
s_=[o[c,'S2','P1+'] for c in C[:2]];print('SEARCH:','FREE CHOICE ADDS' if any(o[c,'P1+','S2'][2]<1 for c in C[:2]) else 'TAKE THE SWAP' if all(x[0]<=1.02 for x in s_) else 'OPEN')
