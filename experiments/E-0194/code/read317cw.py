"""read317cw.py (host): owed 15 by the rule of mk317cw.py / mk317cl.py; 16 texts, end plans"""
import numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/m294_%s_%s.npz';V={};R={};F=('16-20','20-24','24-28','28-32');H=('16-24','24-32')
for t,ps in(('c18',F),('c21',F),('c24',H),('c25',H)):
    Z=[np.load(D%(t,p)) for p in ps];k=np.concatenate([z['kl'][:,0] for z in Z])/2.048;R[t]=np.concatenate([z['rids'] for z in Z]).tolist();assert k.shape[0]==16 and np.isfinite(k).all();V.update({str(n):k[:,i] for i,n in enumerate(Z[0]['names'])})
assert R['c18']==R['c21']==R['c24']==R['c25'];I=np.random.default_rng(0).integers(0,16,(20000,16));o={}
for c in('N4_50 end 4464','N8_50 end 11248'):
    g=lambda a:V[c+' '+a];r=lambda a,b:(a.mean()/b.mean(),*np.quantile(a[I].mean(1)/b[I].mean(1),[.025,.975]));print(c,{a:round(float(g(a).mean()),2) for a in('G','S2','C2','Cw','Cl','P1+')})
    for a in('Cw','Cl'): o[c,a]=r(g(a),g('C2'));print('  %s / C2 %.3f [%.3f, %.3f]'%(a,*o[c,a]),'%s / P1+ %.3f [%.3f, %.3f]'%(a,*r(g(a),g('P1+'))),'%s / S2 %.3f [%.3f, %.3f]'%(a,*r(g(a),g('S2'))))
for a in('Cw','Cl'):
    x=[o[c,a] for c in('N4_50 end 4464','N8_50 end 11248')];print(a,'HOLD' if all(q[0]<=1.02 and q[2]<=1.05 for q in x) else 'DO NOT HOLD' if any(q[1]>1.02 for q in x) else 'OPEN')
