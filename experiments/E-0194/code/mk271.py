"""mk271.py (host): step 271, texts for the NEED weight: the 32 price texts (r104_0, r104_1, arm E, order of price103.rows) and 20 true answers of the counters (step 268, items 0 to 19), as token ids -> E-0191/specs/need271.json"""
import json,os,sys
H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H);import mk268 as M,tokenizers
o={}
for s in('r104_0','r104_1'):
    for x in json.load(open(M.SP+s+'.json'))['rows']:
        if 'E' in(x['meta'].get('set'),x['meta'].get('arm')): o.setdefault(x.get('group') or x['rid'],x)
A=sorted(o.values(),key=lambda x:(len(x['prompt_ids']+x['hist']),x['rid']));T=[dict(rid=x['rid'],ids=x['prompt_ids']+x['hist'],plen=len(x['prompt_ids'])) for x in A];tok=tokenizers.Tokenizer.from_file(M.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');Z=json.load(open(M.SP+'q179t68A.json'))['rows']
for i in range(20): p=Z[i]['prompt_ids'];g=tok.encode(M.gold(*M.gen(i)),add_special_tokens=False).ids;T.append(dict(rid=f'cnt_{i:03d}',ids=p+g,plen=len(p)))
f=M.SP+'need271.json';assert not os.path.exists(f);json.dump(T,open(f,'w'));print(len(A),'price texts, tokens',[len(t['ids']) for t in T[:32]])
