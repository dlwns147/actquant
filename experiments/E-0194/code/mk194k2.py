"""mk194k2.py: step 41 second part (partner p12). KX = the heads where a crosses from positive to not positive after the cure, KN's heads left out; KC = cured a everywhere except in all crossing heads. Prints what the crossing means against the native decay"""
import json,numpy as np
C='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/coef/';m=np.load(C+'LMa0_lin.npz');v=np.load(C+'LVa0_lin.npz');M,V=m['a'],v['a'];mem=np.load(C+'RES16.npz')['mem'];S=np.load(C+'S77_lin.npz')['a']<-.01;x=(M>0)&(V<=0);kn=(M>.002)|(V>.002);print('positive in either',int(((M>0)|(V>0)).sum()),'crossing',int(x.sum()),'of memory > 40',int((x&(mem>40)).sum()),'in S77',int((x&S).sum()),'in KN',int((x&kn).sum()))
r=M*mem;print('heads whose loss is overcome (a > native decay): deployed',int((r>1).sum()),'cured',int((V*mem>1).sum()),'| a x memory, S77 heads: deployed median %.2f, cured %.2f; positive %d -> %d'%(np.median(r[S]),np.median((V*mem)[S]),(M[S]>0).sum(),(V[S]>0).sum()),'| sum |change| x memory: memory<5 %.2f others %.2f'%((abs(V-M)*mem)[mem<5].sum(),(abs(V-M)*mem)[mem>=5].sum()))
print('largest |change| x memory',[(int(i//32),int(i%32),int(mem.ravel()[i]),round(float(r.ravel()[i]),2),round(float((V*mem).ravel()[i]),2)) for i in np.argsort(-(abs(V-M)*mem).ravel())[:20]])
for n,s in(('KX',x&~kn),('KC',~x)):
    a=np.where(s,V,M);np.savez(C+n+'_lin.npz',**dict({k:m[k] for k in m.files},a=a));print(n,int((s&(V!=M)).sum()))
    for k in('0a','0b','1a','1b'): open(C.replace('out/coef','specs')+f'f{n}_{k}.json','w').write(open(C.replace('out/coef','specs')+f'fLMa0_{k}.json').read())
