import glob,csv,sys,json,numpy as np
exec(open('h12_judge.py').read().split('for m,res in HP.items()')[0])
m=sys.argv[1]; Q=m.startswith('Qwen')
KN=glob.glob(f'save/awq_table/2611101700_{m}_{TAG}_finals')[0] if Q else glob.glob(f'save/awq_table/2610150100_{m}_{TAG}_mckpfp16keep')[0]
S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]; P=glob.glob(f'save/awq_table/2611190900_{m}_{TAG}_basins')[0]
for r in csv.DictReader(open(P+'/archs.csv')):
    si=int(r['s0_idx']); kn=load(KN,H,L,2*si+1 if Q else si); s0=load(S0P,H,L,si); x=load(P,H,L,int(r['idx']))
    a=verdict(x,s0); b=verdict(x,kn)
    if a[0]=="INC": print(r["budget"],"INC",a[1],sorted(x)); continue
    print(r['budget'],r['src'].split(':')[2],'Jrank',r['jrank'],'| vs S0',a[0],a[1][:30],'| vs knap',b[0],b[1][:30])
