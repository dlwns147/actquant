"""p3 step 1: write results/p3_lock.json (evaluation set; no scores) + sha256. Args: ext.json"""
import json, sys, hashlib, itertools, collections, numpy as np
e=json.load(open(sys.argv[1])); sc=json.load(open('results/p1_scores.json'))['plans']
ITEMS=None
# the p1 item set: 120 ids; take it from a known 7 MB plan
ref=e['b1fc13']; ITEMS=sorted({k.rsplit('|',1)[0] for a in ref['arms'] for k in a['cells']})
assert len(ITEMS)==120
plans={}
for pid,p in e.items():
    cells={}; jobs=[]
    for a in sorted(p['arms'],key=lambda a:a['file']):
        ids={k.rsplit('|',1)[0] for k in a['cells']}
        if not ids or not ids<=set(ITEMS) or len(ids)<100: continue
        jobs.append(a['file'])
        for k,v in a['cells'].items(): cells.setdefault(k,v)   # first file in sorted order wins duplicates (as p1)
    if not cells: continue
    seeds=sorted({k.rsplit('|',1)[1] for k in cells}); 
    plans[pid]=dict(pid=pid,name=sc.get(pid,{}).get('name') or sorted(jobs)[0].split('/')[1],bytes=p['bytes'],W=p['W'],width_hist=p['bits_hist'],bits=p['bits'],
      kv_plan=''.join(map(str,p['W'])),builder=sc.get(pid,{}).get('built_by'),builder_class=sc.get(pid,{}).get('label'),items=len(ITEMS),seeds=seeds,jobs=jobs,n_cells=len(cells),cells=cells,
      set='7MB' if 6.5e6<=p['bytes']<=7.5e6 else '9MB')
S7=[p for p in plans.values() if p['set']=='7MB']
sec={n:[p['pid'] for p in plans.values() if p['name']==n and p['set']=='9MB'][0] for n in ('D82','DG82','DW16')}
def pairs_of(L):
    out=[]
    for a,b in itertools.combinations(L,2):
        if a['W']!=b['W'] or abs(a['bytes']-b['bytes'])/max(a['bytes'],b['bytes'])>0.002: continue
        if set(a['cells'])&set(b['cells']): out.append([a['pid'],b['pid']])
    return out
lock=dict(items=ITEMS,plans={k:v for k,v in plans.items() if v['set']=='7MB' or k in sec.values()},pairs_7MB=pairs_of(S7),
  secondary=dict(plans=sec,pairs=pairs_of([plans[v] for v in sec.values()]),note='DW82 = DW16 bit for bit (p1)'),
  rule='7 MB: state bytes 6.5-7.5e6; pairs: equal bytes within 0.2%, same KV plan, shared (item,seed) cells; cap 16384; per cell the first job file in sorted order is kept')
n7=len(S7); distinct=[p['name'] for p in S7 if p['n_cells']>0]
print(n7,'plans in 6.5-7.5 MB with accuracy; pairs',len(lock['pairs_7MB']),'; secondary pairs',len(lock['secondary']['pairs']))
body=json.dumps(lock,sort_keys=True)
lock['sha256_of_body_without_this_field']=hashlib.sha256(body.encode()).hexdigest()
json.dump(lock,open('results/p3_lock.json','w'),sort_keys=True)
print(lock['sha256_of_body_without_this_field'])
