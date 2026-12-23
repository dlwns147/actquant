"""mk4.py: step 4. LHU_lin.npz = residual law of HX1017_ou (heads whose fit is not usable keep the deployed law), specs fLHU_k = fLH_k; HX1017_u2 = second pass on HX1017_ou with ah = 0"""
import sys, os, subprocess, numpy as np
R='/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0191/'; D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/'; sys.path.insert(0,R+'code'); import mkcmp
L=np.load(D+'out/coef/HX1017_lin.npz'); l=np.stack([L[x] for x in 'abc'],-1).astype(float); m,ok=mkcmp.fit(np.load(R+'calls/law_out/HX1017_ou.jsonl.gain.npz')['gram'].astype(float).sum(0)); lo,hi=np.array([-.5,-1,-1]),np.array([.02,.5,.5]); H2=np.array([.02,2,2])
bad=((l<=lo)|(l>=hi)).any(-1)|~ok; r=np.where(bad[...,None],l,np.clip(m,lo,H2)); print('kept deployed',int(bad.sum()),'clipped',(np.clip(m,lo,H2)!=m)[~bad].sum(0),'sums a b c deployed',l.sum((0,1)).round(1),'->',r.sum((0,1)).round(1)); np.savez(D+'out/coef/LHU_lin.npz',a=r[...,0],b=r[...,1],c=r[...,2])
for k in (0,1): open(D+f'specs/fLHU_{k}.json','w').write(open(D+f'specs/fLH_{k}.json').read())
subprocess.run([sys.executable,R+'code/mkcmp.py','HX1017','HX1017_u2','--iter','HX1017_ou'],check=True)
f=R+'calls/coef/HX1017_u2_cmp.npz'; z=dict(np.load(f)); z['ah']=z['ah']*0; np.savez(f,**z); q=np.load(R+'calls/coef/HX1017_ou_cmp.npz'); print('ah',abs(z['ah']).max(),'| mean 1+bh, 1+ch first ->',*[(round(1+float(q[x].mean()),3),round(1+float(z[x].mean()),3)) for x in ('bh','ch')])
subprocess.run([sys.executable,R+'code/mkcmp.py','W5S','W5S_u2','--iter','W5S_ou'],check=True); f=R+'calls/coef/W5S_u2_cmp.npz'; z=dict(np.load(f)); z['ah']=z['ah']*0; np.savez(f,**z)
