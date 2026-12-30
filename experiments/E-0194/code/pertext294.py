"""pertext294.py TAG (review 1230-0945 D1, no GPU): would another queue for each TEXT pay? KL by text and queue, clean window. (a) best queue of all texts together; (b) best queue a text, chosen and read on the same tokens (optimistic bound); (c) chosen on every second block of 256 tokens, read on the others, both ways (what repeats inside a text; the bound of any predictor that knew the text's own first-hand losses); (d) the constant queue chosen on the other texts. All / X.
FROZEN: under 3 % in (c) with the upper end of 95 % over texts: no per-text selector is built"""
import sys;T=sys.argv[1];sys.argv=['x','0'];import fit294b as F,numpy as np
V,I=F.load([T]);G=sorted(V['X']);Q=['X']+[a for a in V if a not in 'RX' and len(V[a])==len(G)];cut=lambda g:(lambda p,e:(p+e-1)//128*128-p)(*I['X',g][:2])
D=[np.array([[V[a][g][b:min(b+256,cut(g))].sum() for b in range(F.B0,cut(g)-64,256)] for a in Q]) for g in G];S=np.array([d.sum(1) for d in D]);X=S[:,0];n=len(G);rng=np.random.default_rng(0);W=rng.integers(0,n,(20000,n))
ci=lambda v:'%.3f [%.3f, %.3f]'%(v.sum()/X.sum(),*np.quantile(v[W].sum(1)/X[W].sum(1),(.025,.975)))
print('texts',n,'queues',len(Q)-1);k=S.sum(0).argmin();print('(a) best for all together:',Q[k],ci(S[:,k]));b=S.argmin(1);print('(b) best a text, same tokens:',ci(S.min(1)),[Q[i] for i in b])
c=np.zeros(n)
for i,d in enumerate(D):
    for h in(0,1): c[i]+=d[d[:,h::2].sum(1).argmin(),1-h::2].sum()
print('(c) best a text, read on its other blocks:',ci(c));d=np.array([S[i,np.delete(S,i,0).sum(0).argmin()] for i in range(n)]);print('(d) constant queue from the other texts:',ci(d))
r=[np.corrcoef((e[1:,::2].sum(1)/e[0,::2].sum()),(e[1:,1::2].sum(1)/e[0,1::2].sum()))[0,1] for e in D];print('a queue relative to X, one half of the blocks against the other, correlation inside a text: median %.2f'%np.median(r))
L=np.log(S[:,1:]/X[:,None]);print('between texts sd of log(queue / X): median over queues %.3f'%np.median(L.std(0)))
