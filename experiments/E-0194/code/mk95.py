"""mk95.py: step 95 (= mk92.py, compensated laws D0c, H0c; arms Rac, Rbc). DB7's mean law (D0r, no residual) with parts of HX1017's (H0r): Ra = its a (old content kept) in all heads; Rb = its b, c (new content written) in all heads; K56 = its a only in the heads DB7 wipes and HX1017 keeps; F16 = its a only in the heads HX1017 wipes and DB7 keeps (loss over the native memory, 1 - exp(a mem), apart by more than .5). -> coef, specs b{ARM}_{00..07} = bD0c_*. Host"""
import json,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';C=A+'E-0191/out/coef/';S=A+'E-0191/specs/';d,h=(dict(np.load(C+n+'_lin.npz')) for n in('D0c','H0c'));m=np.minimum(np.load(C+'RES16.npz')['mem'],16384);L=lambda z:1-np.exp(np.minimum(z['a'],0)*m);k=L(d)-L(h)>.5;f=L(h)-L(d)>.5
print('kept by HX',k.sum(),'layers',k.sum(1).tolist(),'memory quartiles',np.percentile(m[k],(25,50,75)).round(),'| let go by HX',f.sum(),'layers',f.sum(1).tolist(),np.percentile(m[f],(25,50,75)).round());al=np.ones_like(k)
for n,(ma,mb) in dict(Rac=(al,~al),Rbc=(~al,al)).items():
    z=dict(d,a=np.where(ma,h['a'],d['a']),b=np.where(mb,h['b'],d['b']),c=np.where(mb,h['c'],d['c']));np.savez(C+n+'_lin.npz',**z);print(n,'sums',[round(float(z[x].sum()),2) for x in 'abc'],'lost head-equivalents %.1f'%L(z).sum())
    for i in range(8): json.dump(json.load(open(S+f'bD0c_{i:02d}.json')),open(S+f'b{n}_{i:02d}.json','w'))
print('D0c %.1f H0c %.1f'%(L(d).sum(),L(h).sum()))
