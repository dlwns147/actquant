"""mk194f2.py: step 47 spec. Items of step 43; F1's thinking + F1's own answer up to the end of its explanation text, then '",\\n    "solution": {' supplied, free with F1's writes; 2 seeds -> specs/ansF1T.json. Container"""
import json,re,collections
from transformers import AutoTokenizer
R='/SSD/actquant_rloop/';T=AutoTokenizer.from_pretrained(R+'models/q35_4b_w4awqclipstd_bf16');TE=248069;G={};B={};C=collections.Counter();o=[]
for i in(0,1):
    for r in json.load(open(R+f'E-0191/specs/ansF1_{i}.json'))['rows']:
        if r['meta']['arm']=='R0': B[r['rid']]=r
W={w['id']:w['gen_ids'] for w in map(json.loads,open(R+'E-0194/b/results/rows_F1_zebra.jsonl'))}
for rid,r in B.items():
    g=W[r['group']];t=r['t_b'];assert g[:t]==r['hist'],rid;a=T.decode(g[t:],skip_special_tokens=False).replace('<|im_end|>','').replace('<|endoftext|>','')
    i=a.rfind('"solution"');p=a[:i] if i>=0 else a;p=re.sub(r'[\s`}]+$','',p);p=re.sub(r'",?\s*$','',p)
    if '"reasoning"' not in p: C['no explanation field']+=1;continue
    n=0;s=''
    while t+n<len(g):
        z=T.decode(g[t:t+n+1],skip_special_tokens=False)
        if len(z)>len(p) or not p.startswith(z): break
        s=z;n+=1
    h=g[:t+n]+T.encode(p[len(s):]+'",\n    "solution": {',add_special_tokens=False);C[('solution there' if i>=0 else 'omitted')+' '+r['meta']['cohort']]+=1
    y=json.loads(json.dumps(r));y.update(rid=rid.replace('_R0_','_T_'),hist=h,t_b=len(h),n_end=len(h)+2000);y['meta'].update(arm='T');o.append(y)
json.dump(dict(plan='F1',rows=o),open(R+'E-0191/specs/ansF1_T.json','w'));print(dict(C),len(o),'\n',repr(T.decode(o[0]['hist'][-60:])),'\n',repr(T.decode(o[5]['hist'][-60:])))
