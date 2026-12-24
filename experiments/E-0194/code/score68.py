"""score68.py: step 68. F1u with layers 0-7 (K0), 8-15 (K1), 16-23 (K2) freed of the codec's error beyond the mean law; references F1u (nothing freed) and FU (all freed); frozen reading of plan.md"""
import json,glob,numpy as np
A='/SSD/actquant_rloop/';C=248069;rg=np.random.default_rng(0)
def rd(p):
    o={}
    for f in sorted(glob.glob(A+p)):
        for r in map(json.loads,open(f)):
            if r['meta']['task']=='zebra': o[r['group']]=(100.*(C in r['gen'][:4096]),len(r['meta']['gold']['rows']))
    assert len(o)==546,(p,len(o));return o
V=dict(F1u=rd('E-0194/b/F1u_0[0-7].jsonl'),FU=rd('E-0191/out/f/t66_FU_[0-3].jsonl'),**{k:rd(f'E-0191/out/f/t68_{k}_[0-3].jsonl') for k in('K0','K1','K2')},HC=rd('E-0194/b/HC_0[0-7].jsonl'))
I=sorted(V['F1u']);h=np.array([V['F1u'][k][1] for k in I]);X={a:np.array([V[a][k][0] for k in I]) for a in V}
def c(d): j=rg.integers(0,len(d),(10000,len(d)));return d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))
q=lambda t:'%+.1f [%.1f, %.1f]'%t
for n,m in(('all',h>0),('2-4 houses',h<=4),('5-6 houses',h>=5)): print(n,int(m.sum()),' '.join('%s %.1f'%(a,X[a][m].mean()) for a in X),'| over F1u:',' '.join(f'{k} {q(c((X[k]-X["F1u"])[m]))}' for k in('K0','K1','K2','FU')),'| sum of bands %.1f'%sum((X[k]-X['F1u'])[m].mean() for k in('K0','K1','K2')))
import os
if all(os.path.exists(A+f'E-0191/out/f/t68_KA_{i}.jsonl.info.json') for i in range(4)):   # matched control, partner p25
    ka=rd('E-0191/out/f/t68_KA_[0-3].jsonl');X['KA']=np.array([ka[k][0] for k in I])
    for n,m in(('all',h>0),('2-4 houses',h<=4),('5-6 houses',h>=5)): print('KA (all freed, same start)',n,'%.1f'%X['KA'][m].mean(),'over F1u',q(c((X['KA']-X['F1u'])[m])),'| FU - KA (other start)',q(c((X['FU']-X['KA'])[m])),'| KA - HC',q(c((X['KA']-X['HC'])[m])))
    gk=X['KA'].mean()-X['F1u'].mean();print('MATCHED:','the START carries most of the gap, no band read' if gk<22.9/2 else 'bands at or over half of %.1f: %s'%(gk,[k for k in('K0','K1','K2') if (X[k]-X['F1u']).mean()>=gk/2 and c(X[k]-X['F1u'])[1]>0]))
else: print('KA not in yet')
g=X['FU'].mean()-X['F1u'].mean();D={k:c(X[k]-X['F1u']) for k in('K0','K1','K2')};big=[k for k in D if D[k][0]>=g/2 and D[k][1]>0]
print('gap %.1f'%g,'| FROZEN:','PLACE '+big[0] if len(big)==1 and all(D[k][0]<g/2 for k in D if k!=big[0]) else 'SPREAD')
