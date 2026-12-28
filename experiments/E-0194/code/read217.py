"""read217.py (host): step 217 against step 215's fR and fS of the SAME item and continuation (seeds paired); items bootstrap, 10,000. Frozen rule: mk217.py. fL + fU against fS: do the two head sets add up?"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/'
d=json.load(open(B+'side_215.json'));d.update(json.load(open(B+'side_217.json')));rg=np.random.default_rng(217)
def ci(v): v=np.array(v);m=v[rg.integers(0,len(v),(10000,len(v)))].mean(1);return '%+.1f [%.1f, %.1f]'%(100*v.mean(),*(100*np.percentile(m,[2.5,97.5])))
M={}
for t in('math','zebra'):
    ids=sorted({k.split('|')[1] for k,v in d.items() if v['task']==t and k[:2]=='fH'})
    g=lambda a,f:np.array([np.mean([float(f(d[f'{a}{s}|{i}'])) for s in '12' if f'fH{s}|{i}' in d and f'{a}{s}|{i}' in d]) for i in ids])
    r=lambda x:x['right'];e=lambda x:x['stopped']
    for a in('fR','fS','fH','fL','fU'):
        R,E=g(a,r),g(a,e);print(t,a,len(ids),'right %.1f ended %.1f'%(100*R.mean(),100*E.mean()),'| minus fR: right',ci(R-g('fR',r)),'ended',ci(E-g('fR',e)));M[t,a]=100*(R-g('fR',r)).mean()
    print(t,'fL + fU - fS right',ci(g('fL',r)+g('fU',r)-g('fS',r)-g('fR',r)))
hi=[a for a in('fH','fL','fU') if M['math',a]>=18];ok=[a for a in hi if M['zebra',a]>=-10]
print('VERDICT','SEPARABLE '+str(ok) if ok else 'NOT' if hi and all(M['zebra',a]<-20 for a in hi) else 'OPEN')
