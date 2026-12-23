"""mkot.py: step 13 (user question 12-23): the write law on other kinds of text. 4 texts each: structured puzzles (own exact-state reasoning, non-benchmark), prose (gov_report), code (lcc), meeting talk (qmsum); 2,048 forced tokens. container, cwd D/E-0191. args: dir with the three jsonl files"""
import json, sys
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); A=json.load(open('specs/sp_DB7.json')); X=[]
P={r['group']:r for r in json.load(open('specs/fGH_0.json'))['rows']}
for r in map(json.loads,open('../E-0190/out/d/EE_0.jsonl')):
    if P[r['group']]['meta']['task']=='struct' and len(r['gen'])>=2100 and len([x for x in X if x[1]=='struct'])<4: X.append((r['group'],'struct',P[r['group']]['prompt_ids'],r['gen'][:2048]))
for k,f in (('prose','gov_report'),('code','lcc'),('talk','qmsum')):
    n=0
    for i,l in enumerate(open(f'{sys.argv[1]}/{f}.jsonl')):
        t=T(json.loads(l)['context'][:60000],add_special_tokens=False)['input_ids']
        if len(t)>=2200: X.append((f'{k}{i}',k,t[:100],t[100:2148])); n+=1
        if n==4: break
assert len(X)==16 and all(len(x[3])==2048 for x in X); a=A['rows'][:3]; R=[]
for g,k,p,h in X:
    for r in a: R.append({**r,'rid':f"{g}_{r['meta']['arm']}",'group':g,'prompt_ids':p,'hist':h,'meta':{**r['meta'],'text':g,'src':k}})
assert len(R[0]['hist'])==len(a[0]['hist'])
for pl in ('HX1017','DB7'): json.dump({**A,'plan':pl,'rows':R},open(f'specs/ot_{pl}.json','w'))
print([(x[0],len(x[2])) for x in X], a[0]['n_end'])
