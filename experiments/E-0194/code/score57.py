"""score57.py: step 57 (mk194q.py): log-odds of the bare quotation mark the F maps wrote, by arm; share of the drop that stopping all loss gives; bootstrap over places"""
import json,numpy as np
B='/SSD/actquant_rloop/E-0194/b/';V={};M={}
for i in range(8):
    for r in map(json.loads,open(B+f'ansQ_{i}.jsonl')): l=min(r['st'][-1][0],-1e-4);V.setdefault(r['meta']['arm'],{})[r['group']]=l-np.log(-np.expm1(l));M[r['group']]=r['meta'];assert len(r['gen'])==r['t_b']
K=sorted(M);assert all(set(v)==set(K) for v in V.values());op=np.array([M[k]['tok'].strip()=='"' for k in K])
bad={'s2fz187351','s2fz187404','s2fz187336','s2fz187439'};gd=np.array([k not in bad for k in K])
for nm,q in(('all',op|True),('genuine opening quote',op&gd),('opening quote',op),('early end',~op)):
    k=np.flatnonzero(q);j=np.random.default_rng(0).integers(0,len(k),(10000,len(k)));z={a:np.array([V[a][K[i]] for i in k]) for a in V};x=z['XT']-z['N'];print('##',nm,len(k),'N %.2f (P median %.2f)  XT %.2f (P median %.4f)'%(z['N'].mean(),np.median(1/(1+np.exp(-z['N']))),z['XT'].mean(),np.median(1/(1+np.exp(-z['XT'])))))
    for a in sorted(V,key=lambda a:(z[a]-z['N']).mean()):
        if a!='N': d=z[a]-z['N'];print('   %-8s %+.2f [%.2f, %.2f] share of XT %.2f [%.2f, %.2f], lower in %.0f %%'%(a,d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5)),d.mean()/x.mean(),*np.percentile(d[j].mean(1)/x[j].mean(1),(2.5,97.5)),100*(d<0).mean()))
