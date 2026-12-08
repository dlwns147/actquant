# Selection-by-D_n verdict: picks vs knapsack and vs S0, per budget, 8 families (HELMET 50 @16K + LongBench 16K); families missing -> reported per side
import os,sys,json,csv,numpy as np
exec(open('tests/analysis/h12_judge.py').read().split('for m,res in HP.items()')[0])
for m,KN,kf in [('Qwen3-8B',f'2611101700_Qwen3-8B_{TAG}_finals',lambda i:2*i+1),('Llama-3.1-8B-Instruct',f'2610150100_Llama-3.1-8B-Instruct_{TAG}_mckpfp16keep',lambda i:i)]:
    OD=f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep'; KD=f'save/awq_table/{KN}'; DD=f'save/awq_table/2611211600_{m}_{TAG}_dnpick'
    S0=list(csv.DictReader(open(OD+'/archs.csv'))); DP=list(csv.DictReader(open(DD+'/archs.csv')))
    print(f'== {m}: pick by D_n vs knapsack | vs our current pick (macro over available families [95% item CI], verdict when all 8 families exist)')
    for i in range(10):
        b=S0[i]['budget']; same=json.loads(DP[i]['arch_json'])==json.loads(S0[i]['arch_json'])
        d=load(OD,H,L,i) if same else load(DD,H,L,i); k=load(KD,H,L,kf(i)); s=load(OD,H,L,i)
        out=[]
        for ref in (k,s):
            P=per(d,ref)
            if not P: out.append('n/a'); continue
            if len(P)==8: v,txt=verdict(d,ref); out.append(f'{v} {txt}')
            else:
                rg2=np.random.default_rng(0); bs=[mac(P,{f:[rg2.integers(len(p),size=len(p)) for p in Pp] for f,Pp in P.items()}) for _ in range(1000)]
                out.append(f'{len(P)} fam {mac(P):+.2f} [{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}]')
        print(f"  {b}{' (= S0)' if same else ''}: vs knapsack {out[0]}  |  vs S0 {out[1]}")
