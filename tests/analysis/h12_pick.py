# H12 selection: per budget, band = candidates whose propagated-pass J (per document, ln) is bootstrap-tied with the lowest-J candidate; pick = lowest A (ln mean propagated attention error)
import json,glob,csv,os,numpy as np
from collections import defaultdict
os.chdir('/home1/leesangjun/SJ/actquant/search'); B='save/awq_table/'; T='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
SP='/home1/leesangjun/SJ/actquant/search/tests/analysis/'
H6=json.load(open(SP+'h6_picks.json')); out={}
for m in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
    R={}
    for f in sorted(glob.glob(B+f'2611170850_propdSR/{m}*/shard*.jsonl')):
        for l in open(f): x=json.loads(l); R[x['id']]=x
    J={i:np.log(np.clip(x['J'],1e-9,None)) for i,x in R.items()}; A={i:float(np.log(np.mean(x['La']))) for i,x in R.items()}
    byb=defaultdict(list)
    for i in sorted(R): byb[i.split(':')[0]].append(i)
    IX=np.random.default_rng(0).integers(0,16,(20000,16)); res=[]
    h6={r['budget']:r for r in H6[m]}
    for b in sorted(byb,key=float):
        ids=byb[b]; s0=min(ids,key=lambda i:J[i].mean())
        band=[i for i in ids if np.percentile((J[i]-J[s0])[IX].mean(1),2.5)<=0]
        pk=min(band,key=lambda i:A[i]); r=h6[b]
        res.append(dict(budget=b,cur=r['cur'],srpick=r['srpick'],h6=r['h6'],h12=pk,band=len(band),n=len(ids)))
        print(m,b,'n',len(ids),'band',len(band),'H12',pk,'cur',r['cur'],'sr',r['srpick'],'h6',r['h6'])
    out[m]=res
    C={c['id']:c for c in json.load(open(f'../twin/srpick_plan_{m}.json'))['configs']}
    rows=[dict(idx=0,arch_json='',budget='',who='',pick='')][:0]
    for r in res:
        if r['h12'] in (r['cur'],r['srpick'],r['h6']): continue
        rows.append(dict(idx=len(rows),arch_json=json.dumps(C[r['h12']]['arch']),budget=r['budget'],who=r['budget']+':H12',pick=r['h12']))
    P=B+f'2611170900_{m}_{T}_h12pick'; os.makedirs(P,exist_ok=True)
    if rows:
        w=csv.DictWriter(open(P+'/archs.csv','w',newline=''),fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(m,'new picks to benchmark',len(rows),[r['pick'] for r in rows])
json.dump(out,open(SP+'h12_picks.json','w'))
