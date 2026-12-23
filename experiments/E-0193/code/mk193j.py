"""step 2 rows: finished FP16-state / KV3 runs (F3) still open at 9,728 cached tokens; recorded tokens forced to there. State FP16 (mode 0, rounded to half each step) until 9,728, then re-encoded into the 7 MB codec, RSR from the next token."""
import json
from collections import Counter
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';E=D+'E-0190/';T0=9728;R=[]
for sp,o in [(f'jF3_{c:02d}',f'j/F3_{c:02d}') for c in range(8)]+[('mF3_1','m/F3_1'),('mF3_2','m/F3_2')]:
    S={x['rid']:x for x in json.load(open(f'{E}specs/{sp}.json'))['rows']}
    for l in open(f'{E}out/{o}.jsonl'):
        r=json.loads(l);x=S[r['rid']];n=T0-len(x['prompt_ids'])
        if len(r['gen'])>n: R.append(dict(x,kind='Q',hist=r['gen'][:n],t_b=n,after='free',actions=[],sched=[[1,['stopq']],[n,['reencode']],[n+1,['rsr']]]))
assert len({x['rid'] for x in R})==len(R);json.dump(dict(plan='HX1017',rows=R),open(D+'E-0193/specs/joint.json','w'))
s=[dict(x,hist=x['hist'][:600],t_b=600,n_end=1100,sched=[[1,['stopq']],[600,['reencode']],[601,['rsr']]]) for x in sorted(R,key=lambda x:len(x['prompt_ids']))[:4]];json.dump(dict(plan='HX1017',rows=s),open(D+'E-0193/specs/jsmoke.json','w'))
print(len(R),Counter((x['meta']['task'],x['meta'].get('rep')) for x in R))
