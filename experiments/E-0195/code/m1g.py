import json; R={r['rid']:r for r in map(json.loads,open('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0195/out/smoke.jsonl'))}
for u in ('mt63_0_s1','mt63_233_s1'):
    g,m=R['G_'+u],R[f'M1_{u}_w']; a,b=g['gen'],m['gen']; c=g['t_b']; n=min(len(a),len(b)); print(u,'M1 = G: first other free token',next((i-c for i in range(n) if a[i]!=b[i]),None),'of',n-c,'| step statistics equal',sum(x==y for x,y in zip(g['st'],m['st'])),'of',min(len(g['st']),len(m['st'])))
E='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0195/newz/'; O='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0195/specs/'
import shutil
for i in range(6):
    d=json.load(open(E+f'z_{i}.json'))['rows']; assert len(d)==42 and all(x['prompt_ids']==y['prompt_ids'] and x['seed']==y['seed'] and not x['hist'] and x['n_end']==y['n_end'] and (x['meta']['pen0'],y['meta']['pen0'])==(1,0) for x,y in zip(d[::2],d[1::2])); shutil.copy(E+f'z_{i}.json',O+f'z_{i}.json')
print('Z SPECS REPLACED')
