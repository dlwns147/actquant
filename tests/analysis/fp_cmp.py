import glob,numpy as np
exec(open('h12_judge.py').read().split('for m,res in HP.items()')[0])
m='Qwen3-8B'; KN=glob.glob(f'save/awq_table/2611101700_{m}_{TAG}_finals')[0]; S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]
fp=load(f'save/awq_table/2611050500_{m}_axis_impact',H,L,0)
def fam(x): return {f:np.mean([np.mean(list(x[t].values())) for t in ts]) for f,ts in FAM.items() if all(t in x for t in ts)}
F=fam(fp); print('FP16', {k:round(v,1) for k,v in F.items()})
B=['4.548','4.750','4.953','5.155','5.357','5.559','5.762','5.964','6.165','6.368']
for i,b in enumerate(B):
    s=fam(load(S0P,H,L,i)); k=fam(load(KN,H,L,2*i+1))
    print(b,'ours-FP16',' '.join(f'{f[:6]} {s[f]-F[f]:+5.1f}' for f in F),'| knap-FP16',' '.join(f'{k[f]-F[f]:+5.1f}' for f in F), f'| macro ours {np.mean([s[f]-F[f] for f in F]):+.2f} knap {np.mean([k[f]-F[f] for f in F]):+.2f}')
