"""cross275.py (step 275b, no GPU): is there a JOINT search to win? Signed first-order effects S (text x cut, drawn labels) of every KV cut and state cut: damage of a SET = E[(sum S)^2] / 2, X uses sum E[S^2] / 2 (max with I). Ratio 1 = units add, order by single price is the search. By base (4, 3, 2)."""
import glob,numpy as np,sched179 as S
R=np.random.default_rng(0)
Z=[np.load(S.O+f'p164h_s0_{p}.npz') for p in S.P4.PARTS];rs=np.concatenate([z['rids'] for z in Z]).tolist();st=np.concatenate([z['st_S1'] for z in Z]).reshape(32,3,768,5)
def kv(P):
    z=[np.load(f) for f in sorted(glob.glob(S.O+P+'_*-*.npz'))];r=np.concatenate([x['rids'] for x in z]).tolist();i=[r.index(x) for x in rs];return np.moveaxis(np.concatenate([x['kv_S1'] for x in z])[i],3,2).reshape(32,3,64,5)
def rat(a,name):      # a [32, 3, units]; bootstrap over texts
    f=lambda w:(w[:,None]*a.sum(-1)**2).sum()/(w[:,None,None]*a**2).sum();v=[f(np.bincount(R.integers(0,32,32),minlength=32)) for _ in range(4000)];print(f'  {name}: (sum)^2 over sum of squares {f(np.ones(32)):.2f} [{np.percentile(v,2.5):.2f}, {np.percentile(v,97.5):.2f}]')
for n,P in((4,'p179h_k1'),(3,'p275_r3'),(2,'p275_r2')):
    k=kv(P);print('KV base',n)
    for c,q in((1,'4 > 3'),(0,'3 > 2')): rat(k[...,c],q+' all 64');rat(k[:,:,:32,c],q+' K');rat(k[:,:,32:,c],q+' V')
print('state (exact base)')
for j,w in((0,2),(1,3),(2,4),(3,6)): rat(st[...,j]-st[...,4],f'8 > {w} all 768 heads')
