import json, csv, os, sys, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); os.chdir('/home1/leesangjun/SJ/actquant/search'); sys.path.insert(0, '.')
from utils.func import get_net_info
T='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
for m,cf_,src in [('Qwen3-8B','qwen3','jpreT5_plan_Qwen3-8B.json'),('Llama-3.1-8B-Instruct','llama','jpreT5_plan_Llama-3.1-8B-Instruct.json')]:
    cfg=json.load(open(f'config/{cf_}.json'))[m]; mem=lambda a: get_net_info(a, cfg, {'w':128,'k':128,'v':128}, n_token=16384, residual_length=128, attn_sink=8)['memory']/2**30
    A=json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep/iter_200.stats'))['archive']; M=[mem(e[0]) for e in A]
    S0=list(csv.DictReader(open(f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep/archs.csv')))[:10]
    cf=[]
    for r in S0:
        b=r['budget']
        if m.startswith('Qwen') and b in ('5.155','5.762'): continue
        ms=mem(json.loads(r['arch_json'])); box=[i for i,x in enumerate(M) if abs(x-ms)<=0.02]; box=sorted(box,key=lambda i:A[i][1])[:50]
        cf+= [dict(id=f'arch:{b}:{k}:{i}',arch=A[i][0]) for k,i in enumerate(box)]
        print(m,b,'box shortlist',len(box))
    s=json.load(open('../twin/'+src)); s['configs']=cf; s['out']=f'save/awq_table/2611181100_jpreArchAll/{m}'
    json.dump(s,open(f'../twin/jpreArchAll_plan_{m}.json','w')); print(m,len(cf))
