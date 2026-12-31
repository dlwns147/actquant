"""read364.py MODEL (host): step 364, one-fold errors e = coded - to be coded (hy364.py fst). Written 12-31 19:4x before any output.
Heads: those that together hold 90 % of |S - exact|^2 under nearest at the last sample (n8, n4 each their own), and all heads (median). A number a head = ratio of sums over folds; over the dominant heads weighted by |e|^2.
 c1, c8 = <e_t, e_t-1> / |e|^2, <e_t, e_t-8> / |e|^2 : errors of successive folds repeat | bias = sum e sign(P) / sum |e| : one-signed towards (-) or away from (+) zero | undo = <e, u> / |u|^2 : share of what nine tokens changed that the code takes back (-1 = all)
READ AS (frozen): in the dominant heads REPEATING ERRORS when c8 >= .1 under nearest and |c8| < .03 under stochastic, in both texts; ONE-SIGNED when |bias| >= .1 under nearest and < .03 under stochastic; UPDATE UNDONE when undo <= -.1 under nearest and > -.03 under stochastic. More than one may hold: then all are named and none is called THE cause. None = the account of p177 is not supported by one-fold errors."""
import sys,json,numpy as np
m=sys.argv[1];D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';V={}
for i in(0,1):
    z=np.load(D+f'rq364_{m}.jsonl.fst{i}.npz');nm=[str(x) for x in z['names']];s=z['s'];e=np.load(D+f'rq364_{m}.jsonl.err{i}.npz')['err'].astype(float)[-1]
    for w in '84':
        E=e[:,nm.index('n'+w)];o=np.argsort(-E.ravel());k=int(np.searchsorted(np.cumsum(E.ravel()[o])/E.sum(),.9))+1;d=o[:k];print(f'text {i}, {w} bit: {k} of {E.size} heads hold 90 % of the error under nearest; stored error energy, stochastic / nearest {e[:,nm.index("s"+w)].sum()/E.sum():.3f}')
        for c in 'ns':
            q=s[:,nm.index(c+w)].reshape(-1,7);r=np.stack([q[:,3]/q[:,0],q[:,4]/q[:,0],q[:,5]/q[:,6],q[:,2]/q[:,1]],-1);W=q[d,0]/q[d,0].sum();v=(W[:,None]*r[d]).sum(0);V[i,w,c]=v
            print('  ','nearest   ' if c=='n' else 'stochastic',' dominant c1 %.3f c8 %.3f bias %.3f undo %.3f'%tuple(v),'| their median',np.nanmedian(r[d],0).round(3),'| median of all heads',np.nanmedian(r,0).round(3),'| |e|^2 / |u|^2',round(q[d,0].sum()/q[d,1].sum(),3))
for w in '84':
    a=lambda j,f,h: all(f(V[i,w,'n'][j]) and h(V[i,w,'s'][j]) for i in(0,1))
    print(w,'bit:',[n for n,y in(('REPEATING ERRORS',a(1,lambda x:x>=.1,lambda x:abs(x)<.03)),('ONE-SIGNED',a(2,lambda x:abs(x)>=.1,lambda x:abs(x)<.03)),('UPDATE UNDONE',a(3,lambda x:x<=-.1,lambda x:x>-.03))) if y] or 'none by the frozen bars')
