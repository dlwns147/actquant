"""mk194s.py: step 14. U1 = only head (10,12) of L22's constants; U21 = L22 without it; U76 = S77 without it. Free specs = L22's halves; fork specs k_U1 = k_EX"""
import numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/';C=D+'out/coef/';w=np.zeros((24,32),bool);w[10,12]=1
for n,b,m in(('U1','L22',w),('U21','L22',~w),('U76','S77',~w)):
    y=dict(np.load(C+b+'_lin.npz'));y['a']=np.where(m,y['a'],0).astype(y['a'].dtype);np.savez(C+n+'_lin.npz',**y);print(n,(y['a']!=0).sum(),y['a'].sum())
    for k in('0a','0b','1a','1b'): open(D+f'specs/f{n}_{k}.json','w').write(open(D+f'specs/fL22_{k}.json').read())
open(D+'specs/k_U1.json','w').write(open(D+'specs/k_EX.json').read())
