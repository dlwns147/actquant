import glob,csv,numpy as np
exec(open('h12_judge.py').read().split('for m,res in HP.items()')[0])
for m in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
    S=f'save/awq_table/2611130100_{m}_{TAG}_top5'; R=list(csv.DictReader(open(S+'/archs.csv')))
    fp=load(glob.glob(f'save/awq_table/*_{m}_axis_impact')[0],H,L,0)
    def mac(x):
        v=[np.mean([np.mean([x[t][k]-fp[t][k] for k in set(x[t])&set(fp[t])]) for t in ts]) for f,ts in FAM.items() if all(t in x for t in ts)]
        return np.mean(v) if len(v)==8 else None
    print('==',m)
    for b in sorted({r['budget'] for r in R},key=float):
        o=[];k=[]
        for r in R:
            if r['budget']!=b: continue
            x=mac(load(S,H,L,int(r['idx'])))
            if x is None: continue
            (o if ':ours:' in r['who'] else k if ':knap:' in r['who'] else []).append((r['who'].split(':')[-1],round(x,2)))
        print(b,'ours top5',o,'| knap top5',k)
