"""mk194m.py: step 7, S77 constants: a = -0.05 in the 77 heads of longest native memory; specs = halves of the L22 free runs"""
import numpy as np
R='/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0191/';D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/';C=D+'out/coef/'
G=np.load(R+'calls/law_out/HX1017_ou.jsonl.gain.npz')['gram'].astype(float).sum(0);sh=-G[...,0,1]/G[...,0,0];o=np.argsort(sh.ravel())[:77];m=np.zeros(768,bool);m[o]=1;m=m.reshape(24,32);z=dict(np.load(C+'L22_lin.npz'));w=z['a']!=0
print('77 slowest: native memory',(1/np.clip(sh[m],1e-4,None)).min().round(),'and more writes; by layer',{int(i):int(c) for i,c in enumerate(m.sum(1)) if c},'| shared with the 22:',[(int(i),int(j)) for i,j in zip(*np.where(m&w))]);z['a']=np.where(m,-.05,0).astype(z['a'].dtype);np.savez(C+'S77_lin.npz',**z)
for k in('0a','0b','1a','1b'): open(D+f'specs/fS77_{k}.json','w').write(open(D+f'specs/fL22_{k}.json').read())
