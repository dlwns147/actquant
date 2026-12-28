"""fit209.py NAME=FILE.. (step 209): a, b, c per head of one write from *.gain.npz ('gram', texts x layers x heads x 4 x 4) with mkcmp.fit, as law39.py; medians over 768 heads and share lost (-a, -b, -c), interval over texts"""
import sys,numpy as np
sys.path.insert(0,'/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0191/code');import mkcmp as K
r=np.random.default_rng(0)
for x in sys.argv[1:]:
    n,f=x.split('=');g=np.load(f)['gram'].astype(float);l,o=K.fit(g.sum(0));m=lambda l:-100*np.median(l.reshape(-1,3),0)
    b=np.array([m(K.fit(g[r.integers(0,len(g),len(g))].sum(0))[0]) for _ in range(200)])
    print(n,g.shape,'bad',int((~o).sum()),'lost % old a, decay+erase b, new c:',np.round(m(l),2),'95 %',np.round(np.percentile(b,[2.5,97.5],0),2).tolist(),'worst tenth c',round(-100*np.percentile(l[...,2],10),1))
