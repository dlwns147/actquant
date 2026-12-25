"""mk96.py: step 96 specs: 128 texts of the exact state (EE rows, E-0187/results), right, own </think>, whole within 8,192: 96 puzzles, 32 maths (seed 0) -> E-0191/specs/t96_{0,1}.json, all tokens forced (hist = the text). Host"""
import json,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';S=A+'E-0191/specs/';TE=248069;SP={x['group']:x for k in range(8) for x in json.load(open(S+f'bA2F_{k:02d}.json'))['rows']};J=json.load(open(S+'p_long.json'));sc=J['rows'][0]['sched'];rg=np.random.default_rng(0);o=[]
for t,n in(('zebra',96),('math',32)):
    R={r['id']:r for r in map(json.loads,open(A+f'E-0187/results/rows_EE_{t}.jsonl'))};P={u['id']:u['value']>0 for u in map(json.loads,open(A+f'E-0187/results/pu_EE_{t}.jsonl'))}
    I=sorted(k for k,r in R.items() if P[k] and len(r['gen_ids'])<=8192 and TE in r['gen_ids'] and not r['hit_cap'] and k in SP);print(t,'usable',len(I),'of',len(R))
    for k in rg.permutation(I)[:n]: g=R[k]['gen_ids'];x=SP[k];o.append(dict(x,rid=k+'@EE96',hist=g,t_b=len(g),n_end=len(g)+1,after='free',actions=[],kind='Q',klref=None,sched=sc,meta=dict(task=t,gold=x['meta']['gold'],n_think=g.index(TE))))
o.sort(key=lambda x:x['t_b']);[json.dump(dict(plan='HX1017',rows=o[i*64:(i+1)*64]),open(S+f't96_{i}.json','w')) for i in(0,1)];print(len(o),'tokens',sum(x['t_b'] for x in o),'longest',o[-1]['t_b'],'of the first half',o[63]['t_b'])
