"""mk194h.py: step 5, L3 = LUa's loss of old content in heads (8,28), (0,31), (9,18) only"""
import numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/';C=D+'out/coef/';z=dict(np.load(C+'LUa_lin.npz'));m=np.zeros_like(z['a'],bool)
for i,j in((8,28),(0,31),(9,18)): m[i,j]=1
z['a']=np.where(m,z['a'],0);assert not z['b'].any() and not z['c'].any();print(z['a'][m]);np.savez(C+'L3_lin.npz',**z)
for k in(0,1): open(D+f'specs/fL3_{k}.json','w').write(open(D+f'specs/fLUa_{k}.json').read())
