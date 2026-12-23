import json,re
from transformers import AutoTokenizer
B='/SSD/actquant_rloop';E=f'{B}/E-0193';T=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16')
for a in('NOSW','BULK'):
    L=[r for r in map(json.loads,open(f'{E}/out/fc{a}.jsonl')) if r['meta']['task']=='zebra' and not r['stopped']];n=0;j=0;w=0
    for i,r in enumerate(L):
        t=T.decode(r['gen'][r['t_b']:]);j+='{' in t;w+=bool(re.search(r'\b(Wait|Let me|let me|Hmm|re-?check|contradiction|assume)',t));
        if i in(0,7,15): print('=====',a,r['rid'],'\n',t[:500].replace('\n',' / '),'\n ...',t[-350:].replace('\n',' / '))
    print('##',a,'capped zebra answers',len(L),'| contain a JSON start',j,'| still reasoning words',w)
