"""mk7.py: step 7. LU2_lin.npz = law of DB7_u1 (DB7 cured of weak update) on its 2-bit heads, 0 elsewhere (= H8's intervention without noise); same fit safeguards as mk4.py; specs = fLH_k"""
import sys, numpy as np
R='/SSD/actquant_rloop/work/rloop/experiments/E-0191/'; D='/SSD/actquant_rloop/E-0191/'; sys.path.insert(0,R+'code'); import mkcmp
L=np.load(D+'out/coef/DB7_lin.npz'); l=np.stack([L[x] for x in 'abc'],-1).astype(float); m,ok=mkcmp.fit(np.load(R+'calls/law_out/DB7_u1.jsonl.gain.npz')['gram'].astype(float).sum(0)); lo,hi=np.array([-.5,-1,-1]),np.array([.02,.5,.5]); H2=np.array([.02,2,2])
bad=((l<=lo)|(l>=hi)).any(-1)|~ok; r=np.where(bad[...,None],l,np.clip(m,lo,H2)); z=np.load(R+'calls/coef/DB7H8_cmp.npz'); n8=np.load(R+'calls/coef/DB7N8_cmp.npz'); u=np.load(R+'calls/coef/DB7_u1_cmp.npz')
two=np.load(sys.argv[1]) if len(sys.argv)>1 else None
import torch; p=torch.load('/SSD/actquant_rloop/E-0189/plans/DB7.pt',map_location='cpu',weights_only=False)['plan']; w=np.array([p[k][0].numpy() for k in sorted(p)]); two=w==2; print('widths',{int(b):int((w==b).sum()) for b in np.unique(w)},'2-bit with constants',int((two&(u['ch']!=0)).sum()))
print('2-bit heads: kept deployed',int((bad&two).sum()),'sums a b c',r[two].sum(0).round(2),'others',r[~two].sum(0).round(2)); r=np.where(two[...,None],r,0); np.savez(D+'out/coef/LU2_lin.npz',a=r[...,0],b=r[...,1],c=r[...,2])
for k in (0,1): open(D+f'specs/fLU2_{k}.json','w').write(open(D+f'specs/fLH_{k}.json').read())
