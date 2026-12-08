# REGRET MEASURE (defined 11-21 11:3x, before reading it): for each model x length x budget, the best-known config = the highest 4-family HELMET macro
# among every config benchmarked in that budget (top-5 pools ours / knapsack, our pick S0, the knapsack final, basin reps where present); regret of an arm =
# best - arm (points), with the best chosen on a bootstrap half of the items and the regret read on the other half (no winner's curse).
import os,json,csv,glob,numpy as np
os.chdir('/home1/leesangjun/SJ/actquant/search'); T='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rg=np.random.default_rng(0)
FAM={'Recall':['json_kv'],'RAG':['kilt_nq','kilt_triviaqa','kilt_hotpotqa','kilt_popqa'],'Re-rank':['msmarco_rerank_psg'],'ICL':['icl_trec_coarse','icl_trec_fine','icl_banking77','icl_clinic150']}
def load(D,sub,idx,L):
    o={}
    for ts in FAM.values():
        for t in ts:
            f=f'{D}/{sub}/helmet_{idx}_len{L}/{t}.jsonl'
            if not os.path.exists(f): return None
            R=[json.loads(l) for l in open(f)]
            if not (R and all('score' in x for x in R)): return None
            o[t]={x['input_sha256']:100*float(x['score'])/(100 if t=='msmarco_rerank_psg' and float(x['score'])>1 else 1) for x in R}
    return o
def mac(X,keys):
    return np.mean([np.mean([np.mean([X[t][k] for k in keys[t]]) for t in ts]) for ts in FAM.values()])
for m,KN,kf in [('Qwen3-8B',f'2611101700_Qwen3-8B_{T}_finals',lambda i:2*i+1),('Llama-3.1-8B-Instruct',f'2610150100_Llama-3.1-8B-Instruct_{T}_mckpfp16keep',lambda i:i)]:
    OD=f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep'; KD=f'save/awq_table/{KN}'; PD=f'save/awq_table/2611130100_{m}_{T}_top5'
    S0=list(csv.DictReader(open(OD+'/archs.csv'))); P5=list(csv.DictReader(open(PD+'/archs.csv')))
    for L,sub in [(16384,'m_helmet50_a100'),(32768,'m_helmet50_32768_a100')]:
        R=[]
        for i in range(10):
            b=S0[i]['budget']; C={'ours':load(OD,sub,i,L),'knap':load(KD,sub,kf(i),L)}
            for r in P5:
                if r['budget']==b: C[r['who']]=load(PD,sub,int(r['idx']),L)
            C={k:v for k,v in C.items() if v}
            if 'ours' not in C or 'knap' not in C: continue
            keys0={t:sorted(set.intersection(*[set(v[t]) for v in C.values()])) for t in C['ours']}
            reg={'ours':[],'knap':[]}
            for _ in range(500):
                A={t:[k for k in ks if rg.random()<.5] for t,ks in keys0.items()}; Bk={t:[k for k in ks if k not in set(A[t])] for t,ks in keys0.items()}
                best=max(C,key=lambda c:mac(C[c],A)); bv=mac(C[best],Bk)
                for a in reg: reg[a].append(bv-mac(C[a],Bk))
            R.append((b,len(C),np.mean(reg['ours']),np.mean(reg['knap'])))
        print(f"== {m} {L//1024}K: budgets {len(R)}, configs per budget {np.mean([r[1] for r in R]):.0f}; regret (points, held-out half) ours mean {np.mean([r[2] for r in R]):.2f} max {np.max([r[2] for r in R]):.2f} | knapsack mean {np.mean([r[3] for r in R]):.2f} max {np.max([r[3] for r in R]):.2f}")
        print('   '+' '.join(f'{r[0]}:{r[2]:.1f}/{r[3]:.1f}' for r in R))
