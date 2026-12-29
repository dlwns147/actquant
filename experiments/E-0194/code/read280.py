"""read280.py STEP (280 | 281): KL(exact || row), m nats a token, 8 held-out texts; ratios with bootstrap 95 % over texts, against W and against b2"""
import sys,glob,numpy as np
Z=[np.load(f) for f in sorted(glob.glob(f'/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/p{sys.argv[1]}_*-*.npz'))];R=Z[0]['rows'].tolist();k=np.concatenate([z['kl'] for z in Z]);m=1e3*k.mean(2);n=len(m);B={8:19008,6:14912,4:10816,3:8768,2:7488};MB=dict(W=6.28,WR=6.28,W4=4.21,W6=3.52,b2=5.75,r64b4=4.67,r32b8=4.42,r32b4=2.85,r32b2=2.21,r64b6=6.24,B63=6.28,K63=6.28,J63=6.28,K49=4.9,J49=4.89,B63u=6.28,K63u=6.28,K49u=4.9,K63x=6.28,J63x=6.28,K49x=4.9,J49x=4.9,K42x=4.21,J42x=4.2)
print('step',sys.argv[1],'texts',n);print('      '+' '.join(f'{r:>8s}' for r in R));[print(f'{i:5d} '+' '.join(f'{v:8.1f}' for v in x)) for i,x in enumerate(m)]
b=np.random.default_rng(0).integers(0,n,(10000,n));mu=lambda r:m[:,R.index(r)]
def q(a,c): x,y=mu(a),mu(c);v=np.percentile(x[b].mean(1)/y[b].mean(1),[2.5,97.5]);return f'{x.mean()/y.mean():6.2f} [{v[0]:.2f}, {v[1]:.2f}]'
for r in R[1:]: print(f'{r:6s} {MB[r]:.2f} MB  mean {mu(r).mean():7.1f} median {np.median(mu(r)):7.1f} | over W {q(r,"W")} | over b2 {q(r,"b2") if "b2" in R else "-"} | by quarter '+' '.join(f'{1e3*v:.0f}' for v in k[:,R.index(r)].mean(0).reshape(4,512).mean(1)))
