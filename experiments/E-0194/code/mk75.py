"""mk75.py: step 75 texts: thinking of the exact state (fL00_*, 160 maths-like development prompts, no benchmark item) to 4,096 tokens or its close; one text per prompt, seeds alternate; p75_0..3.json (8 texts each, random by rng 75), p75_t.json (2 texts for the test). Host"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';TE=248069;R={}
for i in(0,1):
    for h in 'ab':
        for r in map(json.loads,open(D+f'E-0191/out/f/fL00_{i}{h}.jsonl')):
            if r['meta']['kind']=='math': R[r['meta']['hid'],i]=r
H=sorted({k[0] for k in R});assert len(H)==160;p=np.random.default_rng(75).permutation(160)[:34];o=[]
for n,j in enumerate(p):
    r=R[H[j],n%2];g=r['gen'][:4096];g=g[:g.index(TE)+1] if TE in g else g;g=g[:-1] if len(g)<4096 and TE not in g else g
    o.append(dict(rid=f"{H[j]}_{n%2}_75",group=r['group'],prompt_ids=r['prompt_ids'],hist=g,meta=dict(r['meta'],set='cal',think=len(g))))
for n in range(4): json.dump(dict(plan='HX1017',rows=o[n*8:n*8+8]),open(D+f'E-0191/specs/p75_{n}.json','w'))
json.dump(dict(plan='HX1017',rows=o[32:]),open(D+'E-0191/specs/p75_t.json','w'));print(len(o),'texts, tokens',[len(x['hist']) for x in o])
