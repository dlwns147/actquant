"""read317.py (host): step 317, the frozen rules of mk317.py. KL m nats a token, 8 texts, paired bootstrap"""
import numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/m294_c17_%s.npz'
Z=[np.load(D%p) for p in('0-2','2-4','4-6','6-8')];kl=np.concatenate([z['kl'][:,0] for z in Z])/2.048;nm=[str(x) for x in Z[0]['names']];assert kl.shape==(8,len(nm)) and np.isfinite(kl).all()
V={n:kl[:,i] for i,n in enumerate(nm)};I=np.random.default_rng(0).integers(0,8,(20000,8))
def r(a,b): q=V[a][I].mean(1)/V[b][I].mean(1);return V[a].mean()/V[b].mean(),*np.quantile(q,[.025,.975])
for n in nm:
    b=n[:2]+' plain' if n[1]=='K' else n[:5]+' P9';print(f'{n:18s} {V[n].mean():8.2f}   / {b}: %.3f [%.3f, %.3f]'%r(n,b),('law x%.2f'%(V[n].mean()/V[b].mean()/(9/int(n.split("P")[1])))) if n.startswith('all') and n.split('P')[1].isdigit() else '')
A=[r(f'{t} 3b3s',f'{t} plain') for t in('4K','8K')];print('A','PASS' if all(a[0]<=.9 and a[2]<1 for a in A) else 'FAIL')
L=[V[f'all {w} P{p}'].mean()/V[f'all {w} P9'].mean()*p/9 for w in(4,3) for p in(1,2,4)];print('B law','HOLDS' if all(.8<=x<=1.25 for x in L) else 'FAILS',np.round(L,2))
print('C idle slots 8 bit',V['all 8 P1'].mean()<=1,'6 bit',V['all 6 P1'].mean()<=1)
for h in('ls','norm'): D_=[r(f'{t} {h}',f'{t} plain') for t in('4K','8K')];print('D',h,'PASS' if all(a[0]<=.9 for a in D_) else 'FAIL')
