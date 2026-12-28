"""read222.py (host): step 222 by the frozen rule of mk222.py; fR, fS from step 215"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/'
d=json.load(open(B+'side_215.json'));d.update(json.load(open(B+'side_220.json')));d.update(json.load(open(B+'side_222.json')));rg=np.random.default_rng(222);o={}
def ci(v): m=v[rg.integers(0,len(v),(10000,len(v)))].mean(1);return 100*v.mean(),*(100*np.percentile(m,[2.5,97.5]))
for t in('math','zebra'):
    I=sorted({k.split('|')[1] for k,v in d.items() if v['task']==t});g={(a,f):np.array([np.mean([float(d[f'{a}{s}|{i}'][f]) for s in '12']) for i in I]) for a in('fR','fS','fT','fW','fY') for f in('right','stopped')}
    for a in('fR','fS','fT','fW','fY'): print(t,a,'right %.1f ended %.1f right among ended %.1f'%(100*g[a,'right'].mean(),100*g[a,'stopped'].mean(),100*g[a,'right'].sum()/max(1e-9,g[a,'stopped'].sum())))
    for a,b in(('fY','fS'),('fY','fR'),('fY','fT')): o[t,a,b]=ci(g[a,'right']-g[b,'right']);print('  ',t,a,'-',b,'right %+.1f [%.1f, %.1f]'%o[t,a,b],'ended %+.1f [%.1f, %.1f]'%ci(g[a,'stopped']-g[b,'stopped']))
a=o['zebra','fY','fS'];print('VERDICT','FIXED' if a[0]>=25 and a[1]>0 else 'NOT' if a[0]<10 else 'OPEN')
