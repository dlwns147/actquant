import glob,csv,sys,numpy as np
exec(open('h12_judge.py').read().split('for m,res in HP.items()')[0])
m=sys.argv[1]; S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]; P=glob.glob(f'save/awq_table/2611182100_{m}_{TAG}_sens')[0]
R=list(csv.DictReader(open(P+'/archs.csv'))); rg2=np.random.default_rng(0)
for b in sorted({r['budget'] for r in R},key=float):
    s0=load(S0P,H,L,int([r for r in R if r['budget']==b][0]['s0_idx']))
    print('==',m,b,'per-family paired effect of each move vs our pick (points; * = 95% CI excludes 0)')
    print(' '*13+' '.join(f'{f[:8]:>9s}' for f in FAM))
    for r in [r for r in R if r['budget']==b]:
        x=load(P,H,L,int(r['idx'])); Pd=per(x,s0); out=[]
        for f in FAM:
            if f not in Pd: out.append(f'{"-":>9s}'); continue
            Pp=Pd[f]; d=np.mean([p.mean() for p in Pp]); bs=[np.mean([p[rg2.integers(len(p),size=len(p))].mean() for p in Pp]) for _ in range(500)]; lo,hi=np.percentile(bs,[2.5,97.5])
            out.append(f'{d:+8.1f}'+('*' if lo>0 or hi<0 else ' '))
        print(f"{r['move']:12s} "+' '.join(out))
