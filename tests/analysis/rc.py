import glob,csv,numpy as np
exec(open('h12_judge.py').read().split('for m,res in HP.items()')[0])
m='Llama-3.1-8B-Instruct'; S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]; P=glob.glob(f'save/awq_table/2611182100_{m}_{TAG}_sens')[0]
KN=glob.glob(f'save/awq_table/2610150100_{m}_{TAG}_mckpfp16keep')[0]
fp=load(glob.glob(f'save/awq_table/*_{m}_axis_impact')[0],H,L,0)
for nm,x in [('FP16',fp),('S0 4.347',load(S0P,H,L,1)),('knap 4.347',load(KN,H,L,1)),('S0 5.065',load(S0P,H,L,5))]+[(r['budget']+' '+r['move'],load(P,H,L,int(r['idx']))) for r in csv.DictReader(open(P+'/archs.csv'))]:
    if 'H:json_kv' in x: print(f'{nm:22s} recall json_kv {np.mean(list(x["H:json_kv"].values())):.1f}  n {len(x["H:json_kv"])}')
