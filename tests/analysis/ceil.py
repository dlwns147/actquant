import glob,csv,json,numpy as np
from scipy.stats import spearmanr
exec(open('h12_judge.py').read().split('for m,res in HP.items()')[0])
rg2=np.random.default_rng(1)
for m in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
    S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]; P=glob.glob(f'save/awq_table/2611182100_{m}_{TAG}_sens')[0]; R=list(csv.DictReader(open(P+'/archs.csv')))
    D=[]
    for r in R:
        s0=load(S0P,H,L,int(r['s0_idx'])); x=load(P,H,L,int(r['idx'])); Pd=per(x,s0)
        if len(Pd)==8: D.append(Pd)
    rs=[]
    for rep in range(200):   # split items in half per task, macro on each half, Spearman between halves over moves
        A=[];B=[]
        for Pd in D:
            a=[];b=[]
            for f,Pp in Pd.items():
                fa=[];fb=[]
                for p in Pp:
                    ix=rg2.permutation(len(p)); fa.append(p[ix[:len(p)//2]].mean()); fb.append(p[ix[len(p)//2:]].mean())
                a.append(np.mean(fa)); b.append(np.mean(fb))
            A.append(np.mean(a)); B.append(np.mean(b))
        rs.append(spearmanr(A,B)[0])
    r=np.mean(rs); print(m,len(D),'moves: split-half reliability of the measured macro',round(r,2),'-> full-set ceiling (Spearman-Brown)',round(2*r/(1+r),2))
