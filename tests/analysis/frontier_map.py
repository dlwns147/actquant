# Axis impact AT THE FRONTIER: within-budget pairs of frontier configs (top-5 pools ours / knapsack, sensitivity moves, basin reps,
# picks, knapsack finals) -> per family, ridge of score difference on axis x depth bit differences, bootstrap over budgets.
import glob,csv,json,sys,numpy as np
exec(open('/home1/leesangjun/SJ/actquant/search/tests/analysis/h12_judge.py').read().split('for m,res in HP.items()')[0])
def feats(a):
    w=a['q']['w']; L=len(w['mlp.up_proj']); th=[range(0,L//3),range(L//3,2*L//3),range(2*L//3,L)]
    att=np.mean([w[k] for k in w if 'self_attn' in k],0); mlp=np.mean([w[k] for k in w if 'mlp' in k],0)
    return np.array([att[list(t)].mean() for t in th]+[mlp[list(t)].mean() for t in th]+[np.mean([x[0] for x in a['q']['k']]),np.mean([x[0] for x in a['q']['v']]),np.mean(a['p']['k']),np.mean(a['p']['v'])])
FN=['attnE','attnM','attnL','mlpE','mlpM','mlpL','Kbit','Vbit','Kprune','Vprune']
for m in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
    Q=m.startswith('Qwen'); C=[]
    def add(D,rows,bkey='budget'):
        for r in rows:
            try: X=load(D,H,L,int(r['idx']))
            except Exception: continue
            if all(t in X for ts in FAM.values() for t in ts): C.append(dict(b=r[bkey],x=feats(json.loads(r['arch_json'])),X=X))
    for tag in ['top5','sens','basins']:
        for D in glob.glob(f'save/awq_table/*_{m}_{TAG}_{tag}'): add(D,list(csv.DictReader(open(D+'/archs.csv'))))
    S0=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]; add(S0,list(csv.DictReader(open(S0+'/archs.csv')))[:10])
    B=sorted({c['b'] for c in C},key=float); P=[]
    for b in B:
        cs=[c for c in C if c['b']==b]
        for i in range(len(cs)):
            for k in range(i+1,len(cs)):
                Pd=per(cs[i]['X'],cs[k]['X'])
                if len(Pd)<8: continue
                P.append((b,cs[i]['x']-cs[k]['x'],{f:float(np.mean([p.mean() for p in Pp])) for f,Pp in Pd.items()}))
    DX=np.array([p[1] for p in P]); sd=DX.std(0)+1e-9; rg=np.random.default_rng(0)
    print(f'== {m}: {len(C)} frontier configs, {len(P)} within-budget pairs, {len(B)} budgets. Points per +1 average bit (ridge, 95% CI over budget bootstrap; * = CI excludes 0)')
    print(f"{'family':14s} "+' '.join(f'{n:>9s}' for n in FN))
    for f in FAM:
        y=np.array([p[2][f] for p in P]); Bp=np.array([p[0] for p in P])
        def fit(ix):
            Xs=DX[ix]/sd; return np.linalg.solve(Xs.T@Xs+10*np.eye(len(FN)),Xs.T@y[ix])/sd
        w=fit(np.arange(len(P))); bs=[]
        for _ in range(300):
            bb=rg.choice(B,len(B)); ix=np.concatenate([np.where(Bp==b)[0] for b in bb]); bs.append(fit(ix))
        lo,hi=np.percentile(bs,[2.5,97.5],axis=0)
        print(f'{f:14s} '+' '.join(f"{w[j]:+8.1f}{'*' if lo[j]>0 or hi[j]<0 else ' '}" for j in range(len(FN))))
