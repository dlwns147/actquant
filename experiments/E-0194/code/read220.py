"""read220.py (host): step 220 by the frozen rule of mk220.py; fR, fS from step 215"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/'
d=json.load(open(B+'side_215.json'));d.update(json.load(open(B+'side_220.json')));rg=np.random.default_rng(220);o={}
def ci(v): m=v[rg.integers(0,len(v),(10000,len(v)))].mean(1);return 100*v.mean(),*(100*np.percentile(m,[2.5,97.5]))
for t in('math','zebra'):
    I=sorted({k.split('|')[1] for k,v in d.items() if v['task']==t});g={(a,f):np.array([np.mean([float(d[f'{a}{s}|{i}'][f]) for s in '12']) for i in I]) for a in('fR','fS','fT','fW') for f in('right','stopped')}
    for a in('fR','fS','fT','fW'): print(t,a,'right %.1f ended %.1f right among ended %.1f'%(100*g[a,'right'].mean(),100*g[a,'stopped'].mean(),100*g[a,'right'].sum()/max(1e-9,g[a,'stopped'].sum())))
    for a,b in(('fT','fS'),('fW','fS'),('fT','fW'),('fT','fR'),('fW','fR')): o[t,a,b]=ci(g[a,'right']-g[b,'right']);print('  ',t,a,'-',b,'right %+.1f [%.1f, %.1f]'%o[t,a,b],'ended %+.1f [%.1f, %.1f]'%ci(g[a,'stopped']-g[b,'stopped']))
z=lambda a,b:o['zebra',a,b];p=z('fT','fW')
a=o['zebra','fT','fS'];b=o['zebra','fW','fR'];print('VERDICT','2-BIT SLOW HEADS' if a[0]>=25 and a[1]>0 and b[0]<=-25 else 'NOT' if a[0]<10 else 'OPEN')
