import json, csv, os, sys, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); os.chdir('/home1/leesangjun/SJ/actquant/search'); sys.path.insert(0, '.')
from utils.func import get_net_info
T='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
def feat(a):
    w=a['q']['w']; L=len(w['mlp.up_proj']); th=[range(0,L//3),range(L//3,2*L//3),range(2*L//3,L)]
    att=np.mean([w[k] for k in w if 'self_attn' in k],0); mlp=np.mean([w[k] for k in w if 'mlp' in k],0)
    return np.array([att[list(t)].mean() for t in th]+[mlp[list(t)].mean() for t in th]+[np.mean([x[0] for x in a['q']['k']]),np.mean([x[0] for x in a['q']['v']])])
def kmeans(X,k,seed=0):
    rg=np.random.default_rng(seed); C=X[rg.choice(len(X),k,replace=False)]
    for _ in range(100):
        lab=((X[:,None]-C[None])**2).sum(-1).argmin(1); C=np.array([X[lab==j].mean(0) if (lab==j).any() else C[j] for j in range(k)])
    return lab,C
reps={}
for m,cf_ in [('Qwen3-8B','qwen3'),('Llama-3.1-8B-Instruct','llama')]:
    cfg=json.load(open(f'config/{cf_}.json'))[m]; mem=lambda a: get_net_info(a,cfg,{'w':128,'k':128,'v':128},n_token=16384,residual_length=128,attn_sink=8)['memory']/2**30
    A=json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep/iter_200.stats'))['archive']; M=np.array([mem(e[0]) for e in A])
    S0=list(csv.DictReader(open(f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep/archs.csv')))[:10]
    for si,r in enumerate(S0):
        ms=mem(json.loads(r['arch_json'])); box=sorted(np.where(abs(M-ms)<=0.02)[0],key=lambda i:A[i][1])[:200]
        if len(box)<10: continue
        X=np.array([feat(A[i][0]) for i in box]); Z=(X-X.mean(0))/(X.std(0)+1e-9); lab,C=kmeans(Z,5)
        rr=[]
        for j in range(5):
            idx=np.where(lab==j)[0]
            if len(idx): b=box[min(idx)]; rr.append(dict(id=f'basin:{r["budget"]}:{j}:{int(b)}',arch=A[b][0],jrank=int(min(idx))+1,J=A[b][1]))
        reps.setdefault(m,{})[r['budget']]=dict(s0_idx=si,reps=rr); print(m,r['budget'],[x['jrank'] for x in rr])
json.dump(reps,open('/home1/leesangjun/SJ/actquant/search/tests/analysis/basin_reps.json','w'))
