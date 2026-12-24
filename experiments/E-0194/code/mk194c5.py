"""mk194c5.py: step 38, 2 x 2 in the exact state around LC9v: forgetting a = measured law of C9 as deployed (M) or cured (V, three fast heads as deployed); writes b, c = 0 (0) or the cured law's small rest (r). LMa0, LVa0, LMar; LVar = LC9v on file"""
import json,numpy as np
C='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/coef/';s=open('experiments/E-0194/code/law194.py').read();exec(s[s.index('import sys'):s.index('own=')])
x,_=law(C.replace('E-0191/out/coef','E-0194/law')+'C9.jsonl.gain.npz');v=np.load(C+'LC9v_lin.npz');o=np.load(C+'LC9a_lin.npz');f=lambda q:q.astype(v['a'].dtype);z=0*v['b']
A=dict(M=f(x[...,0]),V=v['a']);W=dict(o=(z,z),r=(v['b'],v['c']))
for n,a,w in(('LMa0','M','o'),('LVa0','V','o'),('LMar','M','r')):
    np.savez(C+n+'_lin.npz',**dict({k:v[k] for k in v},a=A[a],b=W[w][0],c=W[w][1]))
    for k in('0a','0b','1a','1b'): open(C.replace('out/coef','specs')+f'f{n}_{k}.json','w').write(open(C.replace('out/coef','specs')+f'fLC9_{k}.json').read())
d=A['M']-o['a'];print('LC9a (borrowed a) - measured a: sum %.2f, largest'%-d.sum(),[(int(i)//32,int(i)%32,round(float(o['a'].ravel()[i]),3),round(float(A['M'].ravel()[i]),3)) for i in np.argsort(-abs(d).ravel())[:8]]);print('positive a: borrowed',int((o['a']>.002).sum()),'measured',int((A['M']>.002).sum()),'cured',int((A['V']>.002).sum()))
