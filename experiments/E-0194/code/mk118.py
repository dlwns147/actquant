"""mk118.py (host): step 118, WHEN is I7's damage to the answer written? The 36 texts of step 116, every token forced, one batch, dyn106.py: state FP16-exact until sw cached tokens, then plan I7. Lanes: 0 = I7 from the first prompt token (as step 114), P = from the first token after the prompt, S = from the price's switch s of step 116 -> t118_I7.json"""
import json
S='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';s={x['rid']:x['meta']['s'] for k in(1024,2048,3072,4096,5120,6144) for x in json.load(open(S+f't116_{k}.json'))['rows']};X={x['rid']:x for i in(0,1) for x in json.load(open(S+f't96_{i}.json'))['rows']};o=[]
for l in'0PS':
    for r in sorted(s): x=X[r];p=len(x['prompt_ids']);w=dict(zip('0PS',(0,p+1,s[r])))[l];assert w==0 or w>p;o.append(dict(x,rid=r+'_'+l,klref=None,sched=[[1,['rsr']]] if l=='0' else [[1,['exact']],[1<<30,['rsr']]],meta=dict(x['meta'],lane=l,sw=w,kv=3,M=1<<40)))
json.dump(dict(plan='I7',cmp='P110_I7',rows=o),open(S+'t118_I7.json','w'));print(len(o),'rows',{k:v for k,v in o[0].items() if k not in('prompt_ids','hist','meta')},len(o[0]['hist']))
