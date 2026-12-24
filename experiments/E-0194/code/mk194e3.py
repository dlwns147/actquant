"""mk194e3.py: step 62 / 62b, end rule for the two references (bfz_HX, bfz_HC; 7 puzzle + 4 maths chunks): texts that ended inside the thinking, end token -> </think>, then free -> E-0191/specs/bfzE_{ARM}.json. Looks at no grade"""
import json
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'
for a in('HX','HC'):
    o=[];n=0
    for k in [f'{i:02d}' for i in range(7)]+[f'm{i}' for i in range(4)]:
        J=json.load(open(R+f'E-0191/specs/bfz_{a}_{k}.json'));S={x['group']:x for x in J['rows']}
        for r in map(json.loads,open(R+f'E-0194/b/bfz_{a}_{k}.jsonl')):
            n+=1
            if not r['stopped'] or 248069 in r['gen']: continue
            h=r['gen'];assert h[-1] in(248046,248044);h=h[:-1]+[248069];x=S[r['group']];x.update(rid=r['group']+'_'+a+'e',hist=h,t_b=len(h),after='free');o.append(x)
    assert n==746;print(a,J['plan'],n,'texts; to continue',len(o),'longest',max([x['t_b'] for x in o],default=0))
    if o: json.dump(dict(plan=J['plan'],rows=o),open(R+f'E-0191/specs/bfzE_{a}.json','w'))
