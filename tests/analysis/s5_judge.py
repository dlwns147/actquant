import glob,numpy as np
exec(open('h12_judge.py').read().split('for m,res in HP.items()')[0])
m='Qwen3-8B'; KN=glob.glob(f'save/awq_table/2611101700_{m}_{TAG}_finals')[0]; S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]
P=glob.glob(f'save/awq_table/2611172000_{m}_{TAG}_wswap5155')[0]; kn=load(KN,H,L,7); s0=load(S0P,H,L,3)
def fam(x,y): return {f:round(float(np.mean([p.mean() for p in Pp])),2) for f,Pp in per(x,y).items()}
print('S0 vs knap',verdict(s0,kn),fam(s0,kn))
for i,nm in enumerate(['attn','mlp','kv','early','mid','late']):
    try: x=load(P,H,L,i); print(nm,'vs knap',verdict(x,kn),'| vs S0',verdict(x,s0),fam(x,s0))
    except Exception as e: print(nm,'pending',repr(e)[:80])
