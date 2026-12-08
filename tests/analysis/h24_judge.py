import glob,csv
exec(open('h12_judge.py').read().split('for m,res in HP.items()')[0])
for m in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
    Q=m.startswith('Qwen'); KN=glob.glob(f'save/awq_table/2611101700_{m}_{TAG}_finals')[0] if Q else glob.glob(f'save/awq_table/2610150100_{m}_{TAG}_mckpfp16keep')[0]
    S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]; P=glob.glob(f'save/awq_table/2611181700_{m}_{TAG}_h24pick')[0]
    print('==',m)
    for r in csv.DictReader(open(P+'/archs.csv')):
        si=int(r['s0_idx']); kn=load(KN,H,L,2*si+1 if Q else si); s0=load(S0P,H,L,si); x=load(P,H,L,int(r['idx']))
        v0=verdict(s0,kn); v1=verdict(x,kn)
        print(r['budget'],'cur',v0[0],v0[1][:22],'| H24',v1[0],v1[1])
