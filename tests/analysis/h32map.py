# REGISTERED 11-20 08:1x: 32K frontier map. Same configs (S0, knapsack 16K config, top-5 ours:2, knap:2) per budget, HELMET 4 families at 16K and 32K;
# ridge price per axis x depth on within-budget pair differences at each length; prediction: K bits / K kept and middle-attention prices larger at 32K.
import os,json,csv,glob,sys,numpy as np
os.chdir('/home1/leesangjun/SJ/actquant/search'); T='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rg=np.random.default_rng(0)
FAM={'Recall':['json_kv'],'RAG':['kilt_nq','kilt_triviaqa','kilt_hotpotqa','kilt_popqa'],'Re-rank':['msmarco_rerank_psg'],'ICL':['icl_trec_coarse','icl_trec_fine','icl_banking77','icl_clinic150']}
FN=['attnE','attnM','attnL','mlpE','mlpM','mlpL','Kbit','Vbit','Kprune','Vprune']
def feats(a):
    w=a['q']['w']; L=len(w['mlp.up_proj']); th=[range(0,L//3),range(L//3,2*L//3),range(2*L//3,L)]
    att=np.mean([w[k] for k in w if 'self_attn' in k],0); mlp=np.mean([w[k] for k in w if 'mlp' in k],0)
    return np.array([att[list(t)].mean() for t in th]+[mlp[list(t)].mean() for t in th]+[np.mean([x[0] for x in a['q']['k']]),np.mean([x[0] for x in a['q']['v']]),np.mean(a['p']['k']),np.mean(a['p']['v'])])
def load(D,idx,L):
    sub='m_helmet50_a100' if L==16384 else f'm_helmet50_{L}_a100'; o={}
    for ts in FAM.values():
        for t in ts:
            f=f'{D}/{sub}/helmet_{idx}_len{L}/{t}.jsonl'
            if not os.path.exists(f): continue
            R=[json.loads(l) for l in open(f)]
            if R and all('score' in x for x in R): o[t]={x['input_sha256']:100*float(x['score'])/(100 if t=='msmarco_rerank_psg' and float(x['score'])>1 else 1) for x in R}
    return o
def fam(a,b):
    if not all(t in a and t in b for ts in FAM.values() for t in ts): return None
    return {f:np.mean([np.mean([a[t][k]-b[t][k] for k in sorted(set(a[t])&set(b[t]))]) for t in ts]) for f,ts in FAM.items()}
for m,KN,kf in [('Qwen3-8B',f'2611101700_Qwen3-8B_{T}_finals',lambda i:2*i+1),('Llama-3.1-8B-Instruct',f'2610150100_Llama-3.1-8B-Instruct_{T}_mckpfp16keep',lambda i:i)]:
    OD=f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep'; KD=f'save/awq_table/{KN}'; PD=glob.glob(f'save/awq_table/2611130100_{m}_{T}_top5')[0]
    S0=list(csv.DictReader(open(OD+'/archs.csv'))); K=list(csv.DictReader(open(KD+'/archs.csv'))); P5=list(csv.DictReader(open(PD+'/archs.csv')))
    C=[]
    for i in range(10):
        b=S0[i]['budget']; cs=[(OD,i,S0[i]['arch_json']),(KD,kf(i),K[kf(i)]['arch_json'])]+[(PD,int(r['idx']),r['arch_json']) for r in P5 if r['budget']==b and r['who'].split(':')[1] in('ours','knap') and r['who'].endswith(':2')]
        for D,ix,aj in cs:
            X={L:load(D,ix,L) for L in (16384,32768)}
            if all(len(X[L])==10 for L in X): C.append(dict(b=b,x=feats(json.loads(aj)),X=X))
    B=sorted({c['b'] for c in C},key=float); P=[]
    for b in B:
        cs=[c for c in C if c['b']==b]
        for i in range(len(cs)):
            for k in range(i+1,len(cs)):
                d={L:fam(cs[i]['X'][L],cs[k]['X'][L]) for L in (16384,32768)}
                if all(d.values()): P.append((b,cs[i]['x']-cs[k]['x'],d))
    DX=np.array([p[1] for p in P]); sd=DX.std(0)+1e-9; Bp=np.array([p[0] for p in P])
    def fit(y,ix): Xs=DX[ix]/sd; return np.linalg.solve(Xs.T@Xs+10*np.eye(len(FN)),Xs.T@y[ix])
    Y={(L,f):np.array([p[2][L][f] for p in P]) for L in (16384,32768) for f in FAM}
    for L in (16384,32768): Y[(L,'macro')]=np.mean([Y[(L,f)] for f in FAM],0)
    BS=[np.concatenate([np.where(Bp==b)[0] for b in rg.choice(B,len(B))]) for _ in range(500)]; al=np.arange(len(P))
    print(f'== {m}: {len(C)} configs with HELMET at 16K and 32K, {len(P)} within-budget pairs, {len(B)} budgets; standardized price (points per SD of bit difference)')
    print(f"{'':16s}"+' '.join(f'{n:>7s}' for n in FN))
    for f in ['macro']+list(FAM):
        for L in (16384,32768): print(f"{f[:8]+' '+str(L//1024)+'K':16s}"+' '.join(f'{v:+7.2f}' for v in fit(Y[(L,f)],al)))
    print('  32K - 16K macro price [95% budget bootstrap]: '+' '.join(f"{n} {fit(Y[(32768,'macro')]-Y[(16384,'macro')],al)[j]:+.2f}[{np.percentile([fit(Y[(32768,'macro')]-Y[(16384,'macro')],ix)[j] for ix in BS],2.5):+.2f},{np.percentile([fit(Y[(32768,'macro')]-Y[(16384,'macro')],ix)[j] for ix in BS],97.5):+.2f}]" for j,n in enumerate(FN) if n in('attnM','Kbit','Kprune','Vbit','Vprune','mlpL')))
