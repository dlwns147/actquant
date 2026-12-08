# LENGTH-TRANSFER read (registered 11-20 11:xx): ours (16K picks) vs knapsack 16K configs on HELMET 50 at 16K / 32K / 64K, per budget
import os,json,csv,glob,numpy as np
from scipy.stats import spearmanr
os.chdir('/home1/leesangjun/SJ/actquant/search'); T='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rg=np.random.default_rng(0)
FAM={'Recall':['json_kv'],'RAG':['kilt_nq','kilt_triviaqa','kilt_hotpotqa','kilt_popqa'],'Re-rank':['msmarco_rerank_psg'],'ICL':['icl_trec_coarse','icl_trec_fine','icl_banking77','icl_clinic150']}
def load(D,sub,idx,L):
    o={}
    for ts in FAM.values():
        for t in ts:
            f=f'{D}/{sub}/helmet_{idx}_len{L}/{t}.jsonl'
            if not os.path.exists(f): continue
            R=[json.loads(l) for l in open(f)]
            if R and all('score' in x for x in R): o[t]={x['input_sha256']:100*float(x['score'])/(100 if t=='msmarco_rerank_psg' and float(x['score'])>1 else 1) for x in R}
    return o
def diff(a,b):
    P={f:[np.array([a[t][k]-b[t][k] for k in sorted(set(a[t])&set(b[t]))]) for t in ts] for f,ts in FAM.items() if all(t in a and t in b for t in ts)}
    if len(P)<4: return None
    fam={f:np.mean([p.mean() for p in Pp]) for f,Pp in P.items()}
    bs=[np.mean([np.mean([p[rg.integers(len(p),size=len(p))].mean() for p in Pp]) for Pp in P.values()]) for _ in range(1000)]
    return fam,np.mean(list(fam.values())),np.percentile(bs,[2.5,97.5])
for m,KN,kf,Ls in [('Qwen3-8B',f'2611101700_Qwen3-8B_{T}_finals',lambda i:2*i+1,[16384,32768]),('Llama-3.1-8B-Instruct',f'2610150100_Llama-3.1-8B-Instruct_{T}_mckpfp16keep',lambda i:i,[16384,32768,65536])]:
    OD=f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep'; KD=f'save/awq_table/{KN}'; S0=list(csv.DictReader(open(OD+'/archs.csv')))
    print(f'== {m}: ours - knapsack, HELMET 4-family macro [95% item CI] per length; families Recall/RAG/Re-rank/ICL')
    res={L:{} for L in Ls}
    for i in range(10):
        line=f"{S0[i]['budget']:>6s}"
        for L in Ls:
            sub='m_helmet50_a100' if L==16384 else f'm_helmet50_{L}_a100'
            r=diff(load(OD,sub,i,L),load(KD,sub,kf(i),L))
            if r is None: line+=f" | {L//1024}K   n/a"; continue
            fam,mac,ci=r; res[L][i]=(fam,mac,ci)
            line+=f" | {L//1024}K {mac:+6.2f} [{ci[0]:+.1f},{ci[1]:+.1f}] "+' '.join(f'{v:+5.1f}' for v in fam.values())
        print(line)
    for L in Ls[1:]:
        com=[i for i in res[L] if i in res[16384]]
        if not com: continue
        sg=np.mean([np.sign(res[L][i][1])==np.sign(res[16384][i][1]) for i in com])
        clr=[i for i in com if (res[16384][i][2][0]>0 or res[16384][i][2][1]<0)]
        sgc=np.mean([np.sign(res[L][i][1])==np.sign(res[16384][i][1]) for i in clr]) if clr else np.nan
        a=[res[16384][i][0][f] for i in com for f in FAM]; b=[res[L][i][0][f] for i in com for f in FAM]
        print(f"  16K -> {L//1024}K: macro sign kept {sg:.2f} of {len(com)} budgets (clear at 16K: {sgc:.2f} of {len(clr)}); Spearman budget x family {spearmanr(a,b)[0]:+.2f}; mean macro 16K {np.mean([res[16384][i][1] for i in com]):+.2f} -> {np.mean([res[L][i][1] for i in com]):+.2f}")
