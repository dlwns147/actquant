"""read317c3.py (host): p158's test by the rule of mk317c3.py; 16 texts, end plans"""
import numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/m294_%s_%s.npz';V={};R={}
for t,ps in(('c18',('16-20','20-24','24-28','28-32')),('c21',('16-20','20-24','24-28','28-32')),('c22',('16-24','24-32'))):
    Z=[np.load(D%(t,p)) for p in ps];k=np.concatenate([z['kl'][:,0] for z in Z])/2.048;R[t]=np.concatenate([z['rids'] for z in Z]).tolist() if 'rids' in Z[0].files else None;assert k.shape[0]==16 and np.isfinite(k).all();V.update({str(n):k[:,i] for i,n in enumerate(Z[0]['names'])})
assert R['c18']==R['c21']==R['c22'];I=np.random.default_rng(0).integers(0,16,(20000,16));o={}
for c in('N4_50 end 4464','N8_50 end 11248'):
    g=lambda a:V[c+' '+a];r=lambda a,b:(a.mean()/b.mean(),*np.quantile(a[I].mean(1)/b[I].mean(1),[.025,.975]));o[c]=r(g('C3'),g('P1+'));print(c,{a:round(float(g(a).mean()),2) for a in('G','S2','C2','C3','P1+')},'C3 / P1+ %.3f [%.3f, %.3f]'%o[c],'C3 / C2 %.3f [%.3f, %.3f]'%r(g('C3'),g('C2')),'share of the gap closed %.2f'%((g('C2').mean()-g('C3').mean())/(g('C2').mean()-g('P1+').mean())))
x=o['N4_50 end 4464'];print('COMMON RATIO + EXCEPTION' if x[0]<=1.02 else 'HEAD PRICES STAY' if x[1]>1.02 else 'OPEN')
