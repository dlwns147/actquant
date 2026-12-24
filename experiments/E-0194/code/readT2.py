"""readT2.py: first JSON error of F1's balanced but broken answers, message and 40 characters around it"""
import json,collections
from transformers import AutoTokenizer
R='/SSD/actquant_rloop/';T=AutoTokenizer.from_pretrained(R+'models/q35_4b_w4awqclipstd_bf16');C=collections.defaultdict(collections.Counter);n=0
for f in('ansF1_0','ansF1_1','ansF1_T'):
    for r in map(json.loads,open(R+f'E-0194/b/{f}.jsonl')):
        a=T.decode(r['gen'],skip_special_tokens=False).split('</think>')[-1];m=r['meta']['arm']
        if not r['stopped']: continue
        a=a[a.find('{'):a.rfind('}')+1]
        try: json.loads(a)
        except json.JSONDecodeError as e:
            C[m][e.msg]+=1;n+=1
            if n%7==0: print(m,r['rid'],e.msg,'at %.2f'%(e.pos/len(a)),repr(a[max(0,e.pos-60):e.pos]),'>>',repr(a[e.pos:e.pos+40]))
print({m:dict(c) for m,c in C.items()})
