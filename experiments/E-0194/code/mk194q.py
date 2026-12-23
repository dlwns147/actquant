"""mk194q.py: step 13 specs. Exact's free maths texts (both seeds), cut right after a paragraph that states an answer ('answer ... is / = / :' with a digit, or \\boxed), first such place in 1,024-6,144 tokens; prefix forced from token 0 under the arm's law, then 1,024 free tokens, 4 seeds. One place per prompt and seed set. specs k_ARM.json; samples printed; no arm seen"""
import json,re,numpy as np
from transformers import AutoTokenizer
R='/SSD/actquant_rloop/';T=AutoTokenizer.from_pretrained(R+'models/q35_4b_w4awqclipstd_bf16');G=json.load(open(R+'E-0191/specs/gold_math.json'))
AN=re.compile(r"(\banswer\b[^\n]{0,30}?(\bis\b|=|:)[^\n]*\d|\\boxed\{)",re.I);NO=re.compile(r"\b(if|should|would|could|format|check|assume|wait|misprint|typo|maybe)\b|\?",re.I);S={x['group']:x for x in json.load(open(R+'E-0191/specs/fLUa_0.json'))['rows']};W=[];use=set();ex=[]
for k in(0,1):
    for l in open(R+f'E-0190/out/d/EE_{k}.jsonl'):
        i=l.index('"st": [');r=json.loads(l[:i]+l[l.rindex('"stopped"'):])
        if r['meta']['item'] not in G or r['group'] in use: continue
        g=r['gen'];n=min(6144,g.index(248069) if 248069 in g else len(g));b=0
        for i in range(n):
            if '\n' in T.decode([g[i]]):
                s=T.decode(g[b:i+1]);b=i+1
                if i>=1024 and AN.search(s) and not NO.search(s):
                    use.add(r['group']);ex.append((r['group'],i+1,s[-90:],T.decode(g[i+1:i+25])));x=S[r['group']]
                    for q in range(4): W.append(dict(x,rid=f"{r['group']}_s{k}@{i+1}q{q}",hist=g[:i+1],t_b=i+1,n_end=i+1+1024,seed=190000+1000*q+len(use),actions=[],sched=[[1,x['actions']]],meta=dict(x['meta'],T=i+1,q=q,think=None)))
                    break
W.sort(key=lambda x:x['t_b']);J=json.load(open(R+'E-0191/specs/fLUa_0.json'))
for a in('EX','T1','L22','S77'): json.dump(dict(J,rows=W),open(R+f'E-0191/specs/k_{a}.json','w'))
print('prompts',len(use),'rows',len(W),'place, quartiles',np.percentile([x['t_b'] for x in W],[0,25,50,75,100]))
for e in ex[::9]: print(e)
print(W[0]['actions'],W[0]['sched'],W[0]['after'],S[W[0]['group']]['t_b'])
