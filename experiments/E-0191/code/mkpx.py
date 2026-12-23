"""mkpx.py: step 18 specs. The maths runs of the EXACT model that closed (</think> at c, 98 texts), forced from token 1 to c + 1, read by plan P (deployed, RSR). Exact's own log-probs are saved in
E-0190 out/d/EE_k.jsonl ('st'); 6 texts are also read by exact rows here as a check. specs/px_{HX1017,W5S,DB7}.json, pxs.json (smoke: 8 short rows of unequal length)"""
import json
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; G=json.load(open(D+'E-0191/specs/gold_math.json')); R=[]
def row(r,k,c,arm,s): return dict(rid=f"{r['group']}_{k}_{arm}",group=r['group'],prompt_ids=r['prompt_ids'],hist=r['gen'][:c+1],kind='Q',t_b=1,actions=[],sched=s,after='forced',seed=1,n_end=c+1,klref=None,meta=dict(arm=arm,k=k,item=r['meta']['item'],c=c))
for k in (0,1):
    for r in map(json.loads,open(D+f'E-0190/out/d/EE_{k}.jsonl')):
        if r['meta']['item'] in G and 248069 in r['gen']: R.append((r,k,r['gen'].index(248069)))
R.sort(key=lambda z:-z[2]); P=[row(*z,'P',[[1,['rsr']]]) for z in R]; E=[row(*z,'EX',[[1,['stopq']]]) for z in R[60:66]]; Z=sorted(P+E,key=lambda r:-r['n_end'])
for p in ('HX1017','W5S','DB7'): json.dump(dict(plan=p,rows=Z),open(D+f'E-0191/specs/px_{p}.json','w'))
S=[]
for i,z in enumerate(Z[60:68]): z=json.loads(json.dumps(z)); n=300-20*i; z['hist']=z['hist'][:n]; z['n_end']=n; S.append(z)
json.dump(dict(plan='W5S',rows=S),open(D+'E-0191/specs/pxs.json','w')); print(len(P),len(E),[r['meta']['arm'] for r in S],sum(r['n_end'] for r in Z))
