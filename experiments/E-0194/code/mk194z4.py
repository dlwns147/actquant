"""mk194z4.py ARM...: step 64 specs. Maths texts of ARM without </think> in the first 14,336 cached tokens: history up to there + </think> + opened box (tail of step 1d), 64 tokens. F1u / F1u2 = the switch: B from the forced </think> on -> E-0191/specs/hz_ARM.json"""
import json,sys
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';X=[248069,271,332,18770,21134,332,271,13682,198,59,76367,90]
for a in sys.argv[1:]:
    o=[];m=0
    for k in range(8):
        J=json.load(open(D+f'E-0191/specs/b{a}_0{k}.json'));S={x['group']:x for x in J['rows']}
        for r in map(json.loads,open(D+f'E-0194/b/{a}_0{k}.jsonl')):
            if r['meta']['task']!='math': continue
            m+=1;x=S[r['group']];n=14336-len(x['prompt_ids'])-2;g=r['gen']
            if len(g)<=n or 248069 in g[:n]: continue
            h=g[:n]+X;x.update(rid=f"{r['group']}@{a}",hist=h,t_b=len(h),n_end=len(h)+64,after='free',actions=[],sched=[[1,['rsr']]]+([[n+1,['toB']]] if a.startswith('F1u') else []));o.append(x)
    assert m==88;json.dump(dict(plan=J['plan'],rows=o),open(D+f'E-0191/specs/hz_{a}.json','w'));print(a,J['plan'],len(o))
