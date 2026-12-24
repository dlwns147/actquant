"""mk194z6.py: step 64m specs (= mk194z4.py on bfz_{HX,HC,F1u}_m0..3) -> E-0191/specs/hm_{ARM}.json"""
import json
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';X=[248069,271,332,18770,21134,332,271,13682,198,59,76367,90]
for a in('HX','HC','F1u'):
    o=[];m=0
    for k in range(4):
        J=json.load(open(D+f'E-0191/specs/bfz_{a}_m{k}.json'));S={x['group']:x for x in J['rows']}
        for r in map(json.loads,open(D+f'E-0194/b/bfz_{a}_m{k}.jsonl')):
            m+=1;x=S[r['group']];n=14336-len(x['prompt_ids'])-2;g=r['gen']
            if len(g)<=n or 248069 in g[:n]: continue
            h=g[:n]+X;x.update(rid=f"{r['group']}@{a}m",hist=h,t_b=len(h),n_end=len(h)+64,after='free',actions=[],sched=[[1,['rsr']]]+([[n+1,['toB']]] if a=='F1u' else []));o.append(x)
    assert m==200;json.dump(dict(plan=J['plan'],rows=o),open(D+f'E-0191/specs/hm_{a}.json','w'));print(a,J['plan'],len(o),'of',m)
