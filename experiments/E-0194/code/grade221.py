"""grade215.py (container, CPU): right answers of step 219 with the grader of the main table (read179a.py's score), right = graded right AND ended by itself; beside it: ended inside the thinking, with a second </think>, tail loops"""
import json,sys,collections
import read179a as A
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained(A.A+'models/q35_4b_w4awqclipstd_bf16');P=A.E;TE=248069;out={}
for a in tuple(sys.argv[1].split(',')):
    for s in sys.argv[2]:
        n=f'q179c50V_{a}{s}';X={x['rid']:x for x in json.load(open(A.SP+n+'.json'))['rows']};W=collections.defaultdict(list)
        for q in A.slim(P+n+'.jsonl'):
            x=X[q['rid']];m=x['meta'];i=q['rid'].split('_')[0];W[m['task']].append(dict(model='hybrid',bench=m['task'],task=m['task'],arm=n,seed=q['seed'],id=i,idx=m['idx'],gold=m['gold'],gen_ids=q['gen'],hit_cap=not q['stopped'],prompt_len=0,n_tokens=len(q['gen']),n_gen=len(q['gen']),text=T.decode(q['gen'],skip_special_tokens=False)))
            out[f'{a}{s}|{i}']=dict(task=m['task'],n=len(q['gen'])-2048,stopped=bool(q['stopped']),closed=TE in q['gen'])
        for t,w in W.items():
            for i,y in A.score(w,n,t,24576).items(): out[f'{a}{s}|{i}']['right']=float(y['value']>0 and not y['hit_cap'])
json.dump(out,open(P+'results/side_cal_'+sys.argv[1].replace(',','')+'.json','w'))
C=collections.defaultdict(list)
for k,v in out.items(): C[k[:2],v['task']].append(v)
for k,v in sorted(C.items()): e=[x for x in v if x['stopped']];print(k,len(v),'right',round(100*sum(x['right'] for x in v)/len(v),1),'ended',len(e),'right among ended',round(100*sum(x['right'] for x in e)/max(1,len(e)),1),'ended without closing the thinking',sum(not x['closed'] for x in e),'closed but not ended',sum(x['closed'] and not x['stopped'] for x in v))
