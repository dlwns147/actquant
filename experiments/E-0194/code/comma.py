"""comma.py: partner p14's finding, recomputed. ZebraLogic answers that do not parse: does one comma before "solution" make them parse and right? Token ids at the close of the explanation, by arm"""
import json,re,sys,os,collections
R='/SSD/actquant_rloop/';sys.path.insert(0,R+'work/rloop/experiments/E-0099/code');from tasks99 import zebra_score
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained(R+'models/q35_4b_w4awqclipstd_bf16');print({s:T.encode(s,add_special_tokens=False) for s in('."','.",','"','",','.",\n','."\n')})
for a in('EE','DBR','RSR','RSR2','HC','HC2','C9u','D9u','D22','DB7u','DB7v','DBX','F0','F1','PT','ET'):
    for d in('E-0194/b/results','E-0190/results/s2','E-0187/results'):
        f=f'{R}{d}/rows_{a}_zebra.jsonl'
        if os.path.exists(f): break
    else: print(a,'no rows');continue
    c=collections.Counter()
    for w in map(json.loads,open(f)):
        t=w['text'].split('</think>')
        if w['hit_cap'] or len(t)<2: c['cut']+=1;continue
        x=t[-1];g=w.get('gold') or w.get('meta',{}).get('gold')
        z=zebra_score(x,g);c['n']+=1
        if z['value']>0: c['right']+=1;continue
        y=re.sub(r'"(\s*\n\s*"solution")',r'",\1',x,count=1)
        c['one comma repairs' if y!=x and zebra_score(y,g)['value']>0 else 'other wrong']+=1
    print(a,dict(c))
