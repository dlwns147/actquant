"""mk65.py: step 65 specs. bfz_{HC,F1u} puzzles still thinking at 4,096 generated tokens -> specs/hw_{HCq0,HCq1,F1uq0,F1uq1}.json (tail of 64y); maths at 8,192 -> hm_{HCe,F1ue}.json (tail of 64m). Container"""
import json
from transformers import AutoTokenizer
B='/SSD/actquant_rloop/';T=AutoTokenizer.from_pretrained(B+'models/q35_4b_w4awqclipstd_bf16');R=B+'E-0191/specs/';TE=248069;X=[248069,271,332,18770,21134,332,271,13682,198,59,76367,90]
def tail(m): return [TE]+T.encode('\n\n{\n    "reasoning": "As worked out above.",\n    "solution": {\n        "House 1": {\n            "'+m['gold']['header'][1]+'": "',add_special_tokens=False)
for a in('HC','F1u'):
    for t,ks,n in(('z',[f'0{i}' for i in range(7)],4096),('m',['m0','m1','m2','m3'],8192)):
        o=[];c=0
        for k in ks:
            J=json.load(open(R+f'bfz_{a}_{k}.json'));S={x['group']:x for x in J['rows']}
            for r in map(json.loads,open(B+f'E-0194/b/bfz_{a}_{k}.jsonl')):
                c+=1;x=S[r['group']];g=r['gen']
                if len(g)<=n or TE in g[:n]: continue
                h=g[:n]+(tail(x['meta']) if t=='z' else X);x.update(rid=x['group']+'@'+a+'65',hist=h,t_b=len(h),n_end=len(h)+(800 if t=='z' else 64),after='free',actions=[],sched=[[1,['rsr']]]+([[n+1,['toB']]] if a=='F1u' else []));x['meta']['t0']=n;o.append(x)
        assert c==(546 if t=='z' else 200)
        if t=='z':
            for i in(0,1): json.dump(dict(plan=J['plan'],rows=o[i::2]),open(R+f'hw_{a}q{i}.json','w'))
        else: json.dump(dict(plan=J['plan'],rows=o),open(R+f'hm_{a}e.json','w'))
        print(a,t,'forced',len(o),'of',c)
