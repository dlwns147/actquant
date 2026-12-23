"""rows of the finished S7/KV3 runs still open at 12,544 cached tokens (99 MB); writes E-0193/specs/open.json (same prompts, seeds, sched) and ref.jsonl (old tokens)"""
import json
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';E=D+'E-0190/';R=[];ref=[]
for sp,o in [(f's2RSR_{c:02d}',f's2/RSR_{c:02d}') for c in range(8)]+[('mRSR_1','m/RSR_1'),('mRSR_2','m/RSR_2')]:
    S={x['rid']:x for x in json.load(open(f'{E}specs/{sp}.json'))['rows']}
    for l in open(f'{E}out/{o}.jsonl'):
        r=json.loads(l);x=S[r['rid']]
        if len(x['prompt_ids'])+len(r['gen'])>=12544: R.append(x);ref.append(dict(rid=r['rid'],gen=r['gen'],stopped=r['stopped']))
assert len({x['rid'] for x in R})==len(R)
json.dump(dict(plan='HX1017',rows=R),open(D+'E-0193/specs/open.json','w'));open(D+'E-0193/specs/ref.jsonl','w').write('\n'.join(map(json.dumps,ref)))
s=[dict(x,n_end=1500) for x in sorted(R,key=lambda x:len(x['prompt_ids']))[:4]];json.dump(dict(plan='HX1017',rows=s),open(D+'E-0193/specs/smoke.json','w'))
from collections import Counter
print(len(R),Counter((x['meta']['task'],x['meta'].get('rep')) for x in R), 'max prompt',max(len(x['prompt_ids']) for x in R))
