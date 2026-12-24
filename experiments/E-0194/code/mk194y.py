"""mk194y.py: step 64y specs, from hy_{ARM}.json (step 64z) + control 1. Tail = </think> + '\n\n{\n    "reasoning": "As worked out above.",\n    "solution": {\n        "House 1": {\n            "COL": "' -> E-0191/specs/hw_{ARM}.json, hw_HCc.json. Container"""
import json,random
from transformers import AutoTokenizer
B='/SSD/actquant_rloop/';T=AutoTokenizer.from_pretrained(B+'models/q35_4b_w4awqclipstd_bf16');R=B+'E-0191/specs/';TE=248069
def tail(m): return [TE]+T.encode('\n\n{\n    "reasoning": "As worked out above.",\n    "solution": {\n        "House 1": {\n            "'+m['gold']['header'][1]+'": "',add_special_tokens=False)
def put(x,h,sw,rid):
    n=len(h);h=h+tail(x['meta']);x.update(rid=rid,hist=h,t_b=len(h),n_end=len(h)+800,after='free',actions=[],sched=[[1,['rsr']]]+([[n+1,['toB']]] if sw else []));x['meta']['t0']=n;return x
for a in('A2u','A2u2','F1u','F1u2','HC','HC2'):
    J=json.load(open(R+f'hy_{a}.json'));o=[]
    for x in J['rows']:
        assert x['hist'][-1]==TE and TE not in x['hist'][:-1] and x['prompt_ids'];p=T.decode(x['prompt_ids']);c=x['meta']['gold']['header'][1];assert f'"House 1": {{\n            "{c}": "___"' in p,(x['rid'],c);o.append(put(x,x['hist'][:-1],a.startswith('F1u'),x['group']+'@'+a+'y'))
    json.dump(dict(plan=J['plan'],rows=o),open(R+f'hw_{a}.json','w'));print(a,len(o))
V={u['id']:u for u in map(json.loads,open(B+'E-0194/b/results/pu_HC_zebra.jsonl'))};S={};G={}
for k in range(8):
    S.update({x['group']:x for x in json.load(open(R+f'bHC_0{k}.json'))['rows']});G.update({r['group']:r['gen'] for r in map(json.loads,open(B+f'E-0194/b/HC_0{k}.jsonl')) if r['meta']['task']=='zebra'})
K=random.Random(0).sample(sorted(k for k in G if V[k]['value']>0 and TE in G[k] and G[k].index(TE)<12000 and G[k].index(TE)>3000),60);o=[put(S[k],G[k][:G[k].index(TE)],False,k+'@HCc') for k in K];json.dump(dict(plan='HX1017',rows=o),open(R+'hw_HCc.json','w'));print('control',len(o))
g=G[K[0]];i=g.index(TE);t=T.decode(g[i+1:]);j=t.index('"House 1"');c=S[K[0]]['meta']['gold']['header'][1];e=t.index('"'+c+'": "',j)+len(c)+5;n=T.encode(t[:e],add_special_tokens=False);print('natural tokens end',[T.decode([z]) for z in g[i+1:][len(n)-6:len(n)+2]],'| ours',[T.decode([z]) for z in tail(S[K[0]]['meta'])[-6:]])
