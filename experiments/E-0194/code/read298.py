"""read298.py: step 298 by the rule frozen in the log (ratio of sums over 8 texts, 95 % over texts)"""
import glob,numpy as np
z=[np.load(f) for f in sorted(glob.glob('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/m294_c3_*.npz'))];n=[str(a) for a in z[0]['names']];k=np.concatenate([q['kl'][:,0] for q in z])/2048*1e3;W=np.random.default_rng(0).integers(0,len(k),(10000,len(k)));c=n.index;print('texts',len(k))
for i,a in enumerate(n): print(f'{a:26s} {k[:,i].mean():6.2f} m nats')
def r(t,A,B): x,y=A[W].sum(1),B[W].sum(1);print(f'{t:44s} {A.sum()/B.sum():.3f} [{np.quantile(x/y,.025):.3f}, {np.quantile(x/y,.975):.3f}]')
for f in(5,10,1000): r(f'(A) equal bytes x{f} / last',k[:,c(f"equal x{f}")],k[:,0])
g=k-k[:,[c('floor')]]
for a,m in(('slow',4),('slow',8),('fast',4)): r(f'(B/C) {a}76 joint / sum of {m} parts',g[:,c(f'{a}76 at 2')],sum(g[:,c(f'{a} part {i} of {m}')] for i in range(m)))
for a,p2,p3 in(('slow',2.64,1.34),('fast',1.67,.33)): print(a,'measured alone 2 / 3 bit',g[:,c(f'{a}76 at 2')].mean().round(2),g[:,c(f'{a}76 at 3')].mean().round(2),'price',p2,p3)
print('slow76 2 > 3 bit inside the last plan',(k[:,0]-k[:,1]).mean().round(2),'price 1.29')
