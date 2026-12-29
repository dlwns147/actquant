"""read278.py (host): frozen reading of step 278 (log 12-30 00:4x). KL(exact || row) per text, mean over 2,048 tokens; ALIVE if a set freeing >= 300 tokens has mean KL <= .5 of W (X's end widths), 95 % upper end of the ratio <= .75, and rnd >= 3 x D25; ZERO row must be 0"""
import glob,numpy as np
Z=[np.load(f) for f in sorted(glob.glob('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/p278_*-*.npz'))];R=Z[0]['rows'].tolist();k=np.concatenate([z['kl'] for z in Z]);m=1e3*k.mean(2);n=len(m);TOK=dict(D25=619,D10=477,K25=932,C25=823)
print('texts',n,'| ZERO row largest',k[:,R.index('ZERO')].max(),'| m nats a token, one line a text');print('      '+' '.join(f'{r:>8s}' for r in R))
for i,x in enumerate(m): print(f'{i:5d} '+' '.join(f'{v:8.2f}' for v in x))
rng=np.random.default_rng(0);b=rng.integers(0,n,(10000,n));mu=lambda r:m[:,R.index(r)];W=mu('W');live=[]
for r in R[3:]:
    q=mu(r);t=q.mean()/W.mean();c=np.percentile(q[b].mean(1)/W[b].mean(1),[2.5,97.5]);g=q-W;d=np.percentile(g[b].mean(1),[2.5,97.5]);print(f'{r:4s} mean {q.mean():7.2f}  over W {t:.2f} [{c[0]:.2f}, {c[1]:.2f}]  minus W {g.mean():+.2f} [{d[0]:+.2f}, {d[1]:+.2f}]  by quarter of the 2,048 tokens '+' '.join(f'{1e3*v:.1f}' for v in k[:,R.index(r)].mean(0).reshape(4,512).mean(1)))
    if r in TOK and t<=.5 and c[1]<=.75: live.append(r)
print('W by quarter '+' '.join(f'{1e3*v:.1f}' for v in k[:,R.index('W')].mean(0).reshape(4,512).mean(1)));s=mu('rnd').mean()/mu('D25').mean();print(f'rnd over D25 {s:.1f} (3 asked)');print('VERDICT','incomplete' if n<8 else 'ALIVE '+str(live) if live and s>=3 else 'DEAD')
