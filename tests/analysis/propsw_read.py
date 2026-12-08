# H13 gate: propagated per-layer readings on the 6 benchmark-measured Qwen3 swap directions (swap is benchmark-BETTER than base in all 6)
import json,glob,numpy as np
R={}
for f in glob.glob(f'/home1/leesangjun/SJ/actquant/search/save/awq_table/{(__import__("sys").argv+["2611171330_propSW"])[1]}/Qwen3-8B*/shard*.jsonl'):
    for l in open(f): r=json.loads(l); R[r['id']]=r
print(len(R),'rows; keys',sorted(k for k in next(iter(R.values())) if k not in('arch',)) if R else '')
D=[('mlpx:4.750:down','mlpx:4.750:SR'),('mlpx:4.750:early','mlpx:4.750:SR'),('mlpx:4.750:knap','mlpx:4.750:SR'),('w5:mlp','w5:S0'),('w5:mid','w5:S0'),('w5:knap','w5:S0')]
def rd(r):
    o={}
    for k in ('J','La','Ld'):
        v=r.get(k); 
        if v is None: continue
        o[k]=float(np.sum(v)) if isinstance(v,list) else float(v)
    if 'Lad' in r: o['lnLa_doc']=float(np.mean(np.log(np.mean(np.array(r['Lad']),1))))
    return o
for k in ('J','La','Ld','lnLa_doc'):
    res=[]
    for s,b in D:
        if s in R and b in R and k in rd(R[s]):
            x,y=rd(R[s])[k],rd(R[b])[k]; res.append((s,round(100*(x/y-1) if k!='lnLa_doc' else 100*(x-y),1),x<y))
    print(k,'right',sum(r[2] for r in res),'/',len(res),res)
