"""mk194e2.py ARM: end-rule specs (as mk194p5.py) straight from the output chunks of a static arm (ARM_00..07 of bARM_*): texts that ended inside the thinking, end token -> </think>, then free -> E-0191/specs/e35_ARM.json (none: no file)"""
import json,sys
a=sys.argv[1];R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';o=[]
for k in range(8):
    J=json.load(open(R+f'E-0191/specs/b{a}_{k:02d}.json'));S={x['group']:x for x in J['rows']}
    for r in map(json.loads,open(R+f'E-0194/b/{a}_{k:02d}.jsonl')):
        if not r['stopped'] or 248069 in r['gen']: continue
        h=r['gen'];assert h[-1] in(248046,248044);h=h[:-1]+[248069];x=S[r['group']];x.update(rid=r['group']+'_'+a+'e',hist=h,t_b=len(h),after='free');o.append(x)
print(a,len(o),'texts, longest',max([x['t_b'] for x in o],default=0))
if o: json.dump(dict(plan=J['plan'],rows=o),open(R+f'E-0191/specs/e35_{a}.json','w'))
