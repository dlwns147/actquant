"""read136b.py NPZ (host): partner p67, written before the full output was read: beside probe136.py's frozen s, the SURVIVING part of the fact itself (index 5: base query on what is left of the difference written at the facts), only heads whose surviving part is >= 1 % of the whole exchange effect (median over texts, S and N pooled); same sets, controls, draws; retrieval by role and gap. A null with few measurable heads is inconclusive"""
import sys,numpy as np
import probe136 as P
z=dict(np.load(sys.argv[1]));S,K,mem=P.sets();r=z['z'].astype(float).reshape(len(z['z']),P.NR,6,768);n=len(r);t=np.arange(n);ri=(z['rep']=='B').astype(int);hit=z['argmax'][:,0]==z['cur'];ask=z['rep']==z['ask']
for g in np.unique(z['gap']): print('gap',g,'current value given: replaced slot asked %.3f, valid slot asked %.3f'%tuple(hit[(z['gap']==g)&m].mean() for m in(ask,~ask)))
q=lambda i,c:np.maximum(r[t,2+2*i,c],1e-30);a,b=ri,1-ri;fr=np.sqrt(np.median(np.concatenate([q(i,5)/q(i,1) for i in(a,b)]),0));ok=fr>=.01;s=(.5*np.log(q(a,5)/q(b,5))).mean(0)
for lab,tm in(('both gaps',t>=0),*((f'gap {g}',z['gap']==g) for g in np.unique(z['gap']))):
    f2=np.sqrt(np.median(np.concatenate([(q(i,5)/q(i,1))[tm] for i in(a,b)]),0));o=f2>=.01;s=(.5*np.log(q(a,5)/q(b,5)))[tm].mean(0);print('##',lab,'measurable heads',int(o.sum()),'of 768')
    for k in S:
        d=[(s[i]-s[c[o[c]]].mean()) for i,c in zip(S[k],K[k]) if o[i] and o[c].any()];m=len(d);print('  ',k,'measurable',int(o[S[k]].sum()),'of',len(S[k]),'| surviving / whole, median %.3g, controls %.3g'%(np.median(f2[S[k]]),np.median(f2[K[k].ravel()])),end=' | ')
        if m<5: print('fewer than 5 pairs: inconclusive');continue
        d=np.array(d);x=d[np.random.default_rng(0).integers(0,m,(10000,m))].mean(1);print('pairs',m,'log S - log N of the surviving part, set - controls %+.3f [%+.3f, %+.3f]'%(d.mean(),*np.percentile(x,(2.5,97.5))))
