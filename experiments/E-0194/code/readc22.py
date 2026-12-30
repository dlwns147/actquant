"""readc22.py (host): step 322 d on Qwen3.5-4B, frozen rule of log 2026-12-31 04:35. KL m nats a token, 8 texts, paired bootstrap; python readc22.py [part ..]"""
import sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/m294_c22_%s.npz';P=sys.argv[1:] or ['0-2','2-4','4-6','6-8']
Z=[np.load(D%p) for p in P];kl=np.concatenate([z['kl'][:,0] for z in Z])/2.048;nm=[str(x) for x in Z[0]['names']];assert kl.shape==(2*len(P),len(nm)) and np.isfinite(kl).all()
V={n:kl[:,i] for i,n in enumerate(nm)};I=np.random.default_rng(0).integers(0,len(kl),(20000,len(kl)));R={}
def r(a,b): q=V[a][I].mean(1)/V[b][I].mean(1);return (V[a].mean()/V[b].mean(),*np.quantile(q,[.025,.975]))
for p in('4','3','2','4K','8K'):
    print(f'{p:3s} dep {V[p+" dep"].mean():7.2f} |',' | '.join('%s %.2f [%.2f, %.2f]'%(c,*R.setdefault((p,c),r(f'{p} {c}',f'{p} dep'))) for c in('depR','nearR','nearW','near')),'| nearR/near %.2f [%.2f, %.2f]'%r(p+' nearR',p+' near'))
for c in('depR','nearR'):
    g=all(R[p,c][0]<=.9 and R[p,c][2]<1 for p in('4K','8K')) and all(R[p,c][0]<=1.05 for p in '432');w=any(R[p,c][0]>1.05 for p in('4','3','2','4K','8K'));print('RULE',c,'GOES IN' if g else 'WORSE somewhere: a basis a head by the price is the next test' if w else 'stays with Mamba-2')
