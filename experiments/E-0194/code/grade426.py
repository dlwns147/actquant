"""grade426.py (container, CPU; step 426) = grade246.py on q179u50{Og,Op,Of,Oz}{0,1}f: right on the forced answer after the common deadline; ids ARM|draw|item|task for read426.py right. Prints no score"""
import json,sys,collections
import read179a as A
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained(A.A+'models/q35_4b_w4awqclipstd_bf16');P=A.E;TE=248069;out={}
for a in ('Og','Op','Of','Oz'):
    for s in '01':
        n=f'q179u50{a}{s}f';X={x['rid']:x for x in json.load(open(A.SP+n+'.json'))['rows']};W=collections.defaultdict(list)
        for q in A.slim(P+n+'.jsonl'):
            x=X[q['rid']];m=x['meta'];i='|'.join([a,s,m['item'],m['task']]);assert q['gen'][:len(X[q['rid']]['hist'])]==X[q['rid']]['hist'];W[m['task']].append(dict(model='hybrid',bench=m['task'],task=m['task'],arm=n,seed=q['seed'],id=i,idx=m['idx'],gold=m['gold'],gen_ids=q['gen'],hit_cap=not q['stopped'],prompt_len=0,n_tokens=len(q['gen']),n_gen=len(q['gen']),text=T.decode(q['gen'],skip_special_tokens=False)))
            out[i]=dict(id=i,stopped=bool(q['stopped']))
        for t,w in W.items():
            for i,y in A.score(w,n,t,24576).items(): out[i]['value']=float(y['value']>0 and not y['hit_cap'])
json.dump(list(out.values()),open(P+'results/score_426.json','x'))
print(len(out),'rows graded, with a grade',sum('value' in v for v in out.values()))
