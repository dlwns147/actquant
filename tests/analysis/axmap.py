import glob,csv,numpy as np
exec(open('h12_judge.py').read().split('for m,res in HP.items()')[0])
for m in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
    D=glob.glob(f'save/awq_table/*_{m}_axis_impact')[0]; R=list(csv.DictReader(open(D+'/archs.csv')))
    H2,L2='m_helmet16k_a5000','m_lb16k_a5000'; fp=load(D,H2,L2,0); print('==',m,'single-axis configs (everything else FP16): family score minus FP16 (points)')
    print(f"{'axis':10s} {'lvl':>4s} "+' '.join(f'{f[:7]:>8s}' for f in FAM))
    for r in R[1:]:
        x=load(D,H2,L2,int(r['idx'])); Pd=per(x,fp)
        if len(Pd)<8: continue
        print(f"{r['axis']:10s} {r['level']:>4s} "+' '.join(f"{np.mean([p.mean() for p in Pd[f]]):+8.1f}" for f in FAM))
