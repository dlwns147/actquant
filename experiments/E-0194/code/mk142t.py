"""mk142t.py (host): step 142, second seed of S8L: bd42T8_00..06 = track kv's AL second seed QL_00..06 (E-0197, parked) with plan U8 + U8h; all other fields equal"""
import json
S='/login2-home/leesangjun/actquant_rloop_parked/E-0197/specs/QL_%02d.json';R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';N=0
ref=json.load(open(R+'bd42S8_00.json'));one={x['group']:x for k in range(7) for x in json.load(open(R+f'bd42S8_{k:02d}.json'))['rows']};A=set()
for k in range(7):
    d=json.load(open(S%k));h={a:b for a,b in d.items() if a!='rows'};assert (h['plan'],h['cmp'],h['pb'])==('HX1017','HX1017_u2',6997856)
    rows=[dict(x,rid=x['group']+'_42T8',meta=dict(x['meta'],arm='d42T8')) for x in d['rows']]
    for x in rows: y=one[x['group']];assert x['prompt_ids']==y['prompt_ids'] and x['seed']!=y['seed'] and x['meta']['M']==y['meta']['M'] and x['meta']['last']==y['meta']['last'] and x['n_end']==y['n_end'];A.add(x['group'])
    o=dict(h,plan='U8',cmp='U8h',real=14598240);assert set(o)=={a for a in ref if a!='rows'},(set(o)^set(ref));json.dump(dict(o,rows=rows),open(R+f'bd42T8_{k:02d}.json','w'));N+=len(rows)
assert N==410 and A==set(one);print('410 rows, same items, caps and lengths as S8L, other seeds')
