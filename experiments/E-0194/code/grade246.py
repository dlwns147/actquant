"""grade246.py (container, CPU) = grade221.py for step 246: ARMS yb60,yb50; the texts are XW's own up to </think> and close by construction; keys group#1 | group#2 as in side_q179*.json; prints NO score"""
import json,sys,collections
import read179a as A
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained(A.A+'models/q35_4b_w4awqclipstd_bf16');P=A.E;TE=248069;out={}
for a in tuple(sys.argv[1].split(',')):
    for s in sys.argv[2]:
        n=f'q179c50V_{a}{s}';X={x['rid']:x for x in json.load(open(A.SP+n+'.json'))['rows']};W=collections.defaultdict(list)
        for q in A.slim(P+n+'.jsonl'):
            x=X[q['rid']];m=x['meta'];i=q['rid'].split('_')[0]+'#'+q['rid'][-1];assert q['gen'][:len(X[q['rid']]['hist'])]==X[q['rid']]['hist'];W[m['task']].append(dict(model='hybrid',bench=m['task'],task=m['task'],arm=n,seed=q['seed'],id=i,idx=m['idx'],gold=m['gold'],gen_ids=q['gen'],hit_cap=not q['stopped'],prompt_len=0,n_tokens=len(q['gen']),n_gen=len(q['gen']),text=T.decode(q['gen'],skip_special_tokens=False)))
            out[f'{a}{s}|{i}']=dict(task=m['task'],n=len(q['gen']),h=len(x['hist']),stopped=bool(q['stopped']),closed=TE in q['gen'])
        for t,w in W.items():
            for i,y in A.score(w,n,t,24576).items(): out[f'{a}{s}|{i}']['right']=float(y['value']>0 and not y['hit_cap'])
json.dump(out,open(P+'results/side_246_'+sys.argv[1].replace(',','')+'.json','w'))
print(len(out),'rows graded')
