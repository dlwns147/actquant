"""rule371.py [FOLDS] (host): step 0 of review 1231-2145 D2. POST HOC, on step 364's statistics (nearest n, stochastic s, 8 and 4 bit, two texts a model): does the scalar recursion e' = a e + rho, with phi = lag-1 correlation of nearest's fold errors, give the ratio of stored error energy stochastic / nearest a head?
 predicted ratio = (one-fold energy s / n) (1 - a phi) / (1 + a phi); a^2 = 1 - (mean one-fold energy of s) / (stored energy of s), clipped to [0, .9999] (independent errors: stored = one-fold / (1 - a^2)); stored = mean of the last 5 of 10 samples
 beside: the local ratio alone (phi = 0). Whole state: predicted from predicted nearest energy = stored s / predicted ratio, summed. Held-width KL stochastic / nearest (r4622, r4629): H1R .067 at 8, .348 at 4; Nemotron .88 at 8, 2.24 at 4"""
import sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';KL=dict(h1r7={'8':.067,'4':.348},nemo4b={'8':.88,'4':2.24})
rk=lambda x:np.argsort(np.argsort(x));sp=lambda a,b:np.corrcoef(rk(a),rk(b))[0,1]
for m in KL:
  for w in '84':
    for i in(0,1):
        z=np.load(D+f'rq364_{m}.jsonl.fst{i}.npz');nm=[str(x) for x in z['names']];s=z['s'];er=np.load(D+f'rq364_{m}.jsonl.err{i}.npz')['err'].astype(float);F=int(sys.argv[1])
        n,t=(s[:,nm.index(c+w)].reshape(-1,7) for c in 'ns');En,Es=(er[-5:,:,nm.index(c+w)].mean(0).ravel() for c in 'ns');k=(En>0)&(Es>0)&(n[:,0]>0)
        n,t,En,Es=n[k],t[k],En[k],Es[k];phi=n[:,3]/n[:,0];a=np.sqrt(np.clip(1-t[:,0]/F/Es,0,.9999));loc=t[:,0]/n[:,0];p=loc*(1-a*phi)/(1+a*phi);r=Es/En
        o=np.argsort(-En);d=o[:int(np.searchsorted(np.cumsum(En[o])/En.sum(),.9))+1]
        f=lambda q,x:f'rank {sp(q[x],r[x]):+.2f} sign right {np.mean((q[x]<1)==(r[x]<1)):.2f}'
        print(f'{m} {w} bit text {i}: measured stored s/n {Es.sum()/En.sum():.2f}, predicted {Es.sum()/(Es/p).sum():.2f}, local alone {Es.sum()/(Es/loc).sum():.2f} | KL s/n {KL[m][w]} | heads: rule {f(p,slice(None))}, local alone {f(loc,slice(None))}, always the majority {max((r<1).mean(),(r>=1).mean()):.2f} | {len(d)} heads with 90 %: rule {f(p,d)}, majority {max((r[d]<1).mean(),(r[d]>=1).mean()):.2f} | median a {np.median(a):.2f} phi {np.median(phi):.2f}, dominant a {np.median(a[d]):.3f} phi {np.median(phi[d]):.2f}')
