"""mk194k3.py: step 42. The 61 heads of KX (a crosses from positive to not positive). KZ = LMa0 with their positive a set to 0 (no hoarding, no forgetting); KO = exact state in all other heads, only these 61 with the cured a"""
import json,numpy as np
C='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/coef/';m=np.load(C+'LMa0_lin.npz');v=np.load(C+'LVa0_lin.npz');M,V=m['a'],v['a'];mem=np.load(C+'RES16.npz')['mem'];x=(M>0)&(V<=0)&~((M>.002)|(V>.002));assert x.sum()==61 and np.array_equal(np.load(C+'KX_lin.npz')['a'],np.where(x,V,M))
print('61 heads, a x memory: deployed median %.3f, cured %.3f; sum a deployed %.4f cured %.4f; memory median %.0f'%(np.median((M*mem)[x]),np.median((V*mem)[x]),M[x].sum(),V[x].sum(),np.median(mem[x])),'per layer',{int(l):int(n) for l,n in zip(*np.unique(np.nonzero(x)[0],return_counts=True))},'other positive heads left',int(((M>0)&~x).sum()))
print('size of the step up to 0: %.2f, below 0: %.2f (sum |a| x memory)'%((M*mem)[x].sum(),-(V*mem)[x].sum()))
for n,a in(('KZ',np.where(x,0,M)),('KO',np.where(x,V,0))):
    np.savez(C+n+'_lin.npz',**dict({k:m[k] for k in m.files},a=a))
    for k in('0a','0b','1a','1b'): open(C.replace('out/coef','specs')+f'f{n}_{k}.json','w').write(open(C.replace('out/coef','specs')+f'fLMa0_{k}.json').read())
