"""mk194n.py: step 8. T1 = only head (17,28) of L22's constants, T21 = L22 without it; specs = halves of the L22 free runs"""
import numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/';C=D+'out/coef/';z=dict(np.load(C+'L22_lin.npz'));w=np.zeros((24,32),bool);w[17,28]=1
for n,m in(('T1',w),('T21',~w)):
    y=dict(z);y['a']=np.where(m,z['a'],0).astype(z['a'].dtype);np.savez(C+n+'_lin.npz',**y);print(n,(y['a']!=0).sum(),y['a'].sum())
    for k in('0a','0b','1a','1b'): open(D+f'specs/f{n}_{k}.json','w').write(open(D+f'specs/fL22_{k}.json').read())
