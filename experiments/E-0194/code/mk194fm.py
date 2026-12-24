"""mk194fm.py: specs of the never-used maths problems (MATH_FRESH194.json) for HX, HC and both possible candidates (A2u; F1u = thinking half of SW): 4 chunks round-robin, row format, seed rule (500001 + idx), cap and end as bfz_* -> E-0191/specs/bfz_{ARM}_m{k}.json. First: the prompt builder reproduces the 88 maths rows of bHC_*"""
import json
from transformers import AutoTokenizer
B='/SSD/actquant_rloop/';T=AutoTokenizer.from_pretrained(B+'models/q35_4b_w4awqclipstd_bf16')
ids=lambda u:T(T.apply_chat_template([{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=True),add_special_tokens=False).input_ids
S=json.load(open(B+'E-0194/MATH_FRESH194.json'));old={x['id']:x for x in json.load(open(B+'work/rloop/experiments/E-0187/results/items_stage2.json'))['fresh_math']};n=0
for k in range(8):
    for r in json.load(open(B+f'E-0191/specs/bHC_{k:02d}.json'))['rows']:
        if r['meta']['task']=='math': assert ids(old[r['meta']['item']]['user'])==r['prompt_ids'];assert set(old[r['meta']['item']])>={'gold'};n+=1
suf=lambda u:u[u.rindex('\n'):];a0={suf(x['user']) for x in old.values()};assert n==88 and len(a0)==1 and all(suf(x['user']) in a0 for x in S) and not {x['id'] for x in S}&set(old)
rows=[dict(rid=f"fm{x['idx']}",group=f"fm{x['idx']}",prompt_ids=ids(x['user']),hist=[],kind='Q',t_b=1,actions=[],sched=[[1,['rsr']]],after='free',seed=500001+int(x['idx']),n_end=16384,klref=None,meta=dict(item=x['id'],idx=int(x['idx']),task='math',gold=x['gold'],label='fresh194',plan=None,bin=None,level=x['level'],subject=x['id'].split('|')[1])) for x in S]
for a,p in(('HX','HX1017'),('HC','HX1017'),('A2u','A2'),('F1u','F1')):
    for k in range(4): json.dump(dict(plan=p,rows=[dict(r,rid=r['rid']+'_'+a,meta=dict(r['meta'],arm=a,plan=a)) for r in rows[k::4]]),open(B+f'E-0191/specs/bfz_{a}_m{k}.json','w'))
print(n,'old rows reproduced;',len(rows),'fresh rows x 4 arms; longest prompt',max(len(r['prompt_ids']) for r in rows))
