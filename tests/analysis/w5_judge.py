import os,sys,io,contextlib,glob,numpy as np
exec(open('h12_judge.py').read().split('for m,res in HP.items()')[0])
m='Qwen3-8B'; P=glob.glob(f'save/awq_table/2611150300_{m}_{TAG}_wswap')[0]
KN=glob.glob(f'save/awq_table/2611101700_{m}_{TAG}_finals')[0]; S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]
kn=load(KN,H,L,13); s0=load(S0P,H,L,6)
print('S0 vs knap', verdict(s0,kn))
for i,nm in [(0,'attn'),(1,'mlp'),(2,'early'),(3,'mid'),(4,'late')]:
    try:
        x=load(P,H,L,i); print(nm,'vs knap',verdict(x,kn),'| vs S0',verdict(x,s0))
        pk=per(x,kn); print('   ',{f:round(float(np.mean([p.mean() for p in Pp])),3) for f,Pp in pk.items()})
    except Exception as e: print(nm,'ERR',repr(e)[:120])
