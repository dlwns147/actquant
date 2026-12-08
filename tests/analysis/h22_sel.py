import glob,csv,json,numpy as np
exec(open('h12_judge.py').read().split('for m,res in HP.items()')[0])
for m in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
    Q=m.startswith('Qwen'); S=f'save/awq_table/2611130100_{m}_{TAG}_top5'; R=list(csv.DictReader(open(S+'/archs.csv')))
    JP={}
    for f in glob.glob(f'save/awq_table/2611180800_jpreT5/{m}/shard*.jsonl'):
        for x in map(json.loads,open(f)): JP[x['id']]=np.mean(x['jpre'])
    KN=glob.glob(f'save/awq_table/2611101700_{m}_{TAG}_finals')[0] if Q else glob.glob(f'save/awq_table/2610150100_{m}_{TAG}_mckpfp16keep')[0]
    S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]
    print('==',m)
    for i,b in enumerate(sorted({r['budget'] for r in R},key=float)):
        c=[r for r in R if r['budget']==b and ':ours:' in r['who'] and 'top5:'+r['who'] in JP]
        if not c: continue
        best=min(c,key=lambda r:JP['top5:'+r['who']]); kn=load(KN,H,L,2*i+1 if Q else i); s0=load(S0P,H,L,i)
        x=load(S,H,L,int(best['idx']))
        v0=verdict(s0,kn); v1=verdict(x,kn) if x else ('NA','')
        print(b,'cur',v0[0],v0[1][:20],'| JPRE pick',best['who'].split(':')[-1],v1[0],v1[1])
