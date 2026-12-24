"""mk194b3.py: step 31 specs: the 634 benchmark items of step 26 (same prompts, seeds), rsr, no extra loss: bC9u_* (plan C9) and bHC_* (plan HX1017)"""
import json
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';n=0
for k in range(8):
    J=json.load(open(R+f'bHF_{k:02d}.json'))
    for r in J['rows']: r['meta'].pop('res');assert r['sched'][0][1]==['rsr'];n+=1
    for a,p in(('C9u','C9'),('HC','HX1017')): J['plan']=p;json.dump(J,open(R+f'b{a}_{k:02d}.json','w'))
print(n)
