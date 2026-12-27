"""read177.py ['' | 2]: the law verdict of step 177 AS AMENDED in plan.md (con177.py law has only the pooled limits; partner p90 point 1). Written before any law of W was measured.
PASS needs both: pooled 159B limits, and heads off by more than .1 in b or c hold at most 20 % of W's changed bytes. '' = first law run (a FAIL there allows the one refit), 2 = after it (a FAIL ends the step)"""
import sys,numpy as np,con177 as C
v=sys.argv[1] if len(sys.argv)>1 else '';w=C.widths();f=lambda n:C.fit(C.gram(C.E+n))[0].reshape(768,3);l,h=f(f's177lW{v}v'),f('s177lRv');ok=C.verdict(l,h,C.table()['law'][C.Q,w],w)
b=np.abs(C.COST[w]-C.COST[C.IA]);o=(np.abs(l-h)[:,1:].max(1)>.1)&(w!=C.IA);s=b[o].sum()/b.sum();print(f'heads off by more than .1: {int(o.sum())}, {int(b[o].sum())} of {int(b.sum())} changed bytes = {s:.3f} (limit .20)');print('STEP 177 LAW','PASS' if ok and s<=.2 else 'FAIL'+(' -> one refit' if not v else ' -> the law cannot be held, step ends'))
