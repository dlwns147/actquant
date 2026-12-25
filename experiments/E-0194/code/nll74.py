"""nll74.py: post hoc, no GPU: step 73's fixed texts, loss of the written tokens (nat per token) and entropy under the seven conditions, paired by text; also tokens the writer drew where the condition finds them unlikely. Host"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/t73_';N=['Fc','C1','C2','K1','Hc','G1','J1'];rg=np.random.default_rng(0);L={};E={};W={}
for n in N:
    for r in map(json.loads,open(D+n+'.jsonl')): s=np.array(r['st'],float)[:r['t_b']-1];L.setdefault(n,{})[r['group']]=-s[:,0].mean()*1000;E.setdefault(n,{})[r['group']]=s[:,3].mean()*1000;W[r['group']]=r['meta']['writer']
I=sorted(W);w=np.array([W[k] for k in I]);A={n:np.array([L[n][k] for k in I]) for n in N};B={n:np.array([E[n][k] for k in I]) for n in N}
c=lambda d:(lambda j:'%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))))(rg.integers(0,len(d),(10000,len(d))))
for nm,m in(('all',w!=''),('by F1u',w=='F1u'),('by HC',w=='HC')):
    print(nm,'loss, nat per 1,000 tokens',{n:round(A[n][m].mean(),1) for n in N},'|',' '.join(f'{a}-{b} {c((A[a]-A[b])[m])}' for a,b in(('C1','Fc'),('C2','Fc'),('K1','Fc'),('G1','Hc'),('J1','Hc'),('Hc','Fc'))),'| entropy',' '.join(f'{a}-{b} {c((B[a]-B[b])[m])}' for a,b in(('C1','Fc'),('C2','Fc'),('K1','Fc'),('J1','Hc'),('Hc','Fc'))))
