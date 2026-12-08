import glob,numpy as np
exec(open('h12_judge.py').read().split('for m,res in HP.items()')[0])
for m,KNd,kn_i,S0n in [('Qwen3-8B','2611101700_{m}_{T}_finals',lambda i:2*i+1,10),('Llama-3.1-8B-Instruct','2610150100_{m}_{T}_mckpfp16keep',lambda i:i,10)]:
    KN=f'save/awq_table/'+KNd.format(m=m,T=TAG); S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]
    fpd=glob.glob(f'save/awq_table/*_{m}_axis_impact')
    if not fpd: print(m,'no fp16'); continue
    fp=load(fpd[0],H,L,0)
    for who,D,f_ in [('ours',S0P,lambda i:i),('knap',KN,kn_i)]:
        out=[]
        for fam_ in ['ICL','Single-doc QA','Re-rank','RAG']:
            ts=FAM[fam_]; d=[]
            for i in range(S0n):
                x=load(D,H,L,f_(i))
                d.append(np.mean([np.mean([x[t][k]-fp[t][k] for k in set(x[t])&set(fp[t])]) for t in ts]))
            d=np.array(d); out.append(f"{fam_[:6]} mean {d.mean():+.2f} (>0 at {int((d>0).sum())}/10)")
        print(m,who,'minus FP16 over 10 budgets:',' | '.join(out))
