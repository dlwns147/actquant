import glob,csv
exec(open('h12_judge.py').read().split('for m,res in HP.items()')[0])
m='Qwen3-8B'; KN=glob.glob(f'save/awq_table/2611101700_{m}_{TAG}_finals')[0]; S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]
P=glob.glob(f'save/awq_table/2611180200_{m}_{TAG}_midsplit')[0]
for r in csv.DictReader(open(P+'/archs.csv')):
    if r['idx']=='2': continue
    si=int(r['s0_idx']); kn=load(KN,H,L,2*si+1); s0=load(S0P,H,L,si); x=load(P,H,L,int(r['idx']))
    print(r['budget'],r['part'],'vs knap',verdict(x,kn),'| vs S0',verdict(x,s0))
