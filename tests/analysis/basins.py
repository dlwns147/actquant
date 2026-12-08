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
for m,cf_,KN,kf,budgets in [('Qwen3-8B','qwen3',f'2611101700_Qwen3-8B_{T}_finals',lambda i:2*i+1,[3,6]),('Llama-3.1-8B-Instruct','llama',f'2610150100_Llama-3.1-8B-Instruct_{T}_mckpfp16keep',lambda i:i,[1,5])]:
    cfg=json.load(open(f'config/{cf_}.json'))[m]; mem=lambda a: get_net_info(a,cfg,{'w':128,'k':128,'v':128},n_token=16384,residual_length=128,attn_sink=8)['memory']/2**30
    A=json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep/iter_200.stats'))['archive']; M=np.array([mem(e[0]) for e in A])
    S0=list(csv.DictReader(open(f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep/archs.csv'))); K=list(csv.DictReader(open(f'save/awq_table/{KN}/archs.csv')))
    for si in budgets:
        s=json.loads(S0[si]['arch_json']); kn=json.loads(K[kf(si)]['arch_json']); ms=mem(s)
        box=[i for i in np.where(abs(M-ms)<=0.02)[0]]; box=sorted(box,key=lambda i:A[i][1])[:200]
        X=np.array([feat(A[i][0]) for i in box]); mu,sd=X.mean(0),X.std(0)+1e-9; Z=(X-mu)/sd
        lab,C=kmeans(Z,5); fs=(feat(s)-mu)/sd; fk=(feat(kn)-mu)/sd
        cs=((C-fs)**2).sum(1).argmin(); ck=((C-fk)**2).sum(1).argmin()
        print(f"== {m} {S0[si]['budget']} box top-200 by J; 5 clusters (attn/MLP per third + K/V bits, z-scored)")
        for j in range(5):
            idx=np.where(lab==j)[0]; Js=[A[box[i]][1] for i in idx]
            print(f"  cluster {j}: n {len(idx):3d} best-J rank {min(idx)+1:3d} min J {min(Js):.4f} | centroid attn {X[idx,:3].mean(0).round(2)} mlp {X[idx,3:6].mean(0).round(2)}" + ('  <- our pick' if j==cs else '') + ('  <- nearest to knapsack' if j==ck else ''))
        print(f"  knapsack dist to own nearest centroid {np.sqrt(((C[ck]-fk)**2).sum()):.2f} vs typical member dist {np.sqrt(((Z-C[lab])**2).sum(1)).mean():.2f}; knapsack attn {feat(kn)[:3].round(2)} mlp {feat(kn)[3:6].round(2)}")
