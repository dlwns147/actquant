# REGISTERED 11-22 04:5x winner's-curse test: (ln J_S0 - ln J_knap) on the search documents vs 32 held-out documents, per budget, both models
import json,glob,numpy as np
rg=np.random.default_rng(0)
def rd(p):
    o={}
    for f in glob.glob(p):
        for x in map(json.loads,open(f)): o[x['id']]=np.array(x['J'])
    return o
for m in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
    S=rd(f'save/awq_table/2611220450_jcurse/{m}/search/shard*.jsonl'); Hd=rd(f'save/awq_table/2611220450_jcurse/{m}/held/shard*.jsonl')
    B=sorted({k.split(':')[1] for k in S},key=float); ds=[];dh=[]
    print(f'== {m}: ln J(S0) - ln J(knap)  [doc-bootstrap 95% CI]; negative = J prefers our pick')
    for b in B:
        row=[]
        for name,R,acc in (('search',S,ds),('held',Hd,dh)):
            a,k=R[f'S0:{b}'],R[f'knap:{b}']; d=np.log(a.mean())-np.log(k.mean()); acc.append(d)
            bs=[]
            for _ in range(2000):
                ix=rg.integers(len(a),size=len(a)); bs.append(np.log(a[ix].mean())-np.log(k[ix].mean()))
            row.append(f'{name} {d:+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]')
        print(f'   {b}: '+'  |  '.join(row))
    print(f'   mean over budgets: search {np.mean(ds):+.3f}, held-out {np.mean(dh):+.3f}; held - search {np.mean(dh)-np.mean(ds):+.3f} (prediction on Qwen3: > 0)')
