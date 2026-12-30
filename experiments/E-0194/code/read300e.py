"""read300e.py: step 300 e, rule frozen in log.md 12-30 16:01: KL(exact state, KV 4 || row), from X's first cut to the reference row's first cut, 40 texts"""
import pairsx as P,numpy as np
M,rc=P.load('q179c50V_fE','../info300e.json','_300g',ext='.jsonl.sxe.npz');print('texts',len(rc),'arms',sorted(M))
P.show(M,rc,(('F','X'),('G','F'),('G','X')),'X')
for c in('N4','N8'): print(c,"before X's first cut, m nats a token:",{a:round(float(1e3*np.mean([M[f'{a}{c}_50'][g][0][:M[f"X{c}_50"][g][1]].mean() for g in rc])),2) for a in 'XFG'})
