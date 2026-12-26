"""inter190.py (host), partner p68, no GPU: E-0190's interaction of state plan and KV width, (HX1017 - DB7 at KV 2 bit) - (the same at KV 3 bit), 634 items, one seed, cap 16,384, by the original's whole text; split into ENDING and RIGHT AMONG TEXTS ALL FOUR ARMS ENDED. Arms: RSR, DBR (KV 3), RH2, R2 (KV 2)"""
import json, numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; E=A+'E-0190/results/'; TK=('math','zebra'); TE=248069; J=lambda f: map(json.loads,open(f)); S=dict(RSR='s2',DBR='s3',RH2='s4',R2='r2'); P={a:{(t,u['id']):u for t in TK for u in J(E+f'{d}/pu_{a}_{t}.jsonl')} for a,d in S.items()}; I=sorted(P['R2']); assert len(I)==634 and all(set(P[a])==set(I) for a in P)
W=[{(t,r['id']):len(r['gen_ids']) if TE in r['gen_ids'] and len(r['gen_ids'])<16384 else 10**6 for t in TK for r in J(A+f'E-0194/b/results/rows_{n}_{t}.jsonl')} for n in ('REF','REF2')]; B={k:max(w[k] for w in W) for k in I}
rg=np.random.default_rng(0)
def ci(d): m=d[rg.integers(0,len(d),(10000,len(d)))].mean(1); return '%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(m,(2.5,97.5)))
for cap in (8192,16384):
    end=lambda a,k: not P[a][k]['hit_cap'] and P[a][k]['n_gen']<=cap; rt=lambda a,k: 100.*(end(a,k) and P[a][k]['value']>0); en=lambda a,k: 100.*end(a,k)
    print('=== right within',cap)
    for nm,h in (('all',lambda k:1),('maths',lambda k:k[0]=='math'),('puzzles',lambda k:k[0]=='zebra'),('original by 4,096',lambda k:B[k]<=4096),('4,096-8,192',lambda k:4096<B[k]<=8192),('8,192-16,384',lambda k:8192<B[k]<=16384),('not in 16,384',lambda k:B[k]>16384)):
        K=[k for k in I if h(k)]; f=lambda g: np.array([g('RH2',k)-g('R2',k)-g('RSR',k)+g('DBR',k) for k in K]); C=[k for k in K if all(end(a,k) for a in P)]; c=lambda a: sum(P[a][k]['value']>0 for k in C)
        print(f'{nm:20} {len(K):4} right HX3 DB3 HX2 DB2 '+' '.join('%.1f'%np.mean([rt(a,k) for k in K]) for a in ('RSR','DBR','RH2','R2')),'| interaction right',ci(f(rt)),'| ended',ci(f(en)),f'| all four ended {len(C)}: right',c('RSR'),c('DBR'),c('RH2'),c('R2'))
