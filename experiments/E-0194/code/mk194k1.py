"""mk194k1.py: step 41 laws, exact state, a only: a as deployed (LMa0) with the cured a (LVa0) put in a subset. KF = 2-bit heads of native memory under 5 writes; KS = all other heads; K5 = the five largest changes; KN = the heads whose a is above 0 as deployed or after (state fed instead of eroded)"""
import json,numpy as np
C='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/coef/';m=np.load(C+'LMa0_lin.npz');v=np.load(C+'LVa0_lin.npz');M,V=m['a'],v['a'];mem=np.load(C+'RES16.npz')['mem'];d=abs(V-M);top=np.zeros_like(d,bool);top.ravel()[np.argsort(-d.ravel())[:5]]=True;f=mem<5
for n,s in(('KF',f),('KS',~f),('K5',top),('KN',(M>.002)|(V>.002))):
    a=np.where(s,V,M);np.savez(C+n+'_lin.npz',**dict({k:m[k] for k in m.files},a=a));print(n,int((s&(d>1e-4)).sum()),'heads changed, sum of change %.2f'%(a-M).sum())
    for k in('0a','0b','1a','1b'): open(C.replace('out/coef','specs')+f'f{n}_{k}.json','w').write(open(C.replace('out/coef','specs')+f'fLMa0_{k}.json').read())
