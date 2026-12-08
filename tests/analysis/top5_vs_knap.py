import os,sys,io,contextlib,csv,glob,json,numpy as np
exec(open('/home1/leesangjun/SJ/actquant/search/tests/analysis/h6_judge.py').read().split('for m,res in HP.items():')[0])
for m in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
    Q=m.startswith('Qwen'); KN=glob.glob(f'save/awq_table/2611101700_{m}_{TAG}_finals')[0] if Q else glob.glob(f'save/awq_table/2610150100_{m}_{TAG}_mckpfp16keep')[0]
    TP=glob.glob(f'save/awq_table/2611130100_{m}_{TAG}_top5')[0]; R=list(csv.DictReader(open(TP+'/archs.csv')))
    B=sorted({r['budget'] for r in R},key=float); print('==',m)
    for i,b in enumerate(B):
        kn=load(KN,H,L,2*i+1 if Q else i); out=[]
        for r in R:
            if r['budget']!=b or not r['who'].split(':')[1]=='ours': continue
            try: x=load(TP,H,L,int(r['idx']))
            except Exception as e: out.append('err'); continue
            v=verdict(x,kn); out.append(f"{r['who'].split(':')[-1]}:{v[0]}{v[1].split(' ')[0] if v[0]!='INC' else ''}")
        print(b,' '.join(out))
