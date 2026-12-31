"""read355s.py (host): step 355 rule (3), mk355.py: static GGA+PW split, N4 .60, prompt exact (r60G) - prompt coded (a60G), paired by item and seed, bootstrap over items"""
import json,numpy as np
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179%s60G.json';A,B=(json.load(open(P%c))['rows'] for c in 'ra');assert set(A)==set(B) and len(A)==400
J=sorted({i[:-2] for i in A});W=np.random.default_rng(0).integers(0,len(J),(20000,len(J)))
for n,V in(('new',A),('old',B)): v=list(V.values());print(n,'right %.1f'%(100*np.mean([x['right'] for x in v])),{t:round(100*np.mean([x['right'] for x in v if x['task']==t]),1) for t in('math','zebra')},'not ended %.1f'%(100*np.mean([not x['stopped'] for x in v])),'full %.1f'%(100*np.mean([x['full']>0 for x in v])),'tokens %.0f'%np.mean([x['n'] for x in v]),'end rule',sum(x['rule'] for x in v))
for t in('','math','zebra'):
    d=np.array([50.*sum(A[i+s]['right']-B[i+s]['right'] for s in('#1','#2')) for i in J]);k=np.array([t in('',A[i+'#1']['task']) for i in J]);b=np.where(k,d,0)[W].sum(1)/k[W].sum(1);print(t or 'all','new - old %+.1f [%.1f, %.1f]'%(d[k].mean(),*np.percentile(b,[2.5,97.5])))
    if not t: print('FROZEN (3)','STATIC ROWS MEASURED AGAIN' if d.mean()>=3 and np.percentile(b,2.5)>0 else 'static rows not first; main dynamic rows N4 .50 first')
