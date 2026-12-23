"""mk194b.py: step 1b. The forced-close texts of E-0193 step 5 (d_F3, d_RSR) with the answer box opened at once after </think>: '**Final Answer**\\n\\n\\boxed{' ; no room to reason, 64 tokens. Score = first box against the gold"""
import json
from transformers import AutoTokenizer
B='/SSD/actquant_rloop';T=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16');s=T.encode('**Final Answer**\n\n$$\n\\boxed{',add_special_tokens=False);print(s,repr(T.decode(s)))
for a in('F3','RSR'):
    J=json.load(open(f'{B}/E-0193/specs/d_{a}.json'))
    for x in J['rows']: assert x['hist'][-2:]==[248069,271] and x['t_b']==len(x['hist']) and not x['actions'];x['hist']=x['hist']+s;x['t_b']=len(x['hist']);x['n_end']=x['t_b']+64
    json.dump(J,open(f'{B}/E-0193/specs/b_{a}.json','w'));print(a,len(J['rows']),J['rows'][0]['sched'],J['rows'][0]['t_b'])
