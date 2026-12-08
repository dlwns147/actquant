import os,sys,io,contextlib,csv,glob,json,numpy as np
exec(open('/home1/leesangjun/SJ/actquant/search/tests/analysis/h6_judge.py').read().split('for m,res in HP.items():')[0])
m='Qwen3-8B'; res=HP[m]; S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]; KN=glob.glob(f'save/awq_table/2611101700_{m}_{TAG}_finals')[0]
SR=glob.glob(f'save/awq_table/2611140600_{m}_{TAG}_srpick')[0]; NP=glob.glob(f'save/awq_table/2611170300_{m}_{TAG}_h6pick')[0]
rows={d:{r['budget']:int(r['idx']) for r in csv.DictReader(open(d+'/archs.csv'))} for d in (SR,NP)}
HB=glob.glob(f'save/awq_table/2611162100_{m}_{TAG}_h4bj')[0]; rh={r['budget']:int(r['idx']) for r in csv.DictReader(open(HB+'/archs.csv'))}
print('fam order',list(FAM))
for i,r in enumerate(res):
    b=r['budget']; kn=load(KN,H,L,2*i+1); out=[]
    for nm,x in [('cur',load(S0P,H,L,i)),('H6',load(NP,H,L,rows[NP][b]) if b in rows[NP] else load(SR,H,L,rows[SR][b]) if b in rows[SR] else None),('H4bJ',load(HB,H,L,rh[b]) if b in rh else None)]:
        if x is None: continue
        P=per(x,kn); out.append(nm+' '+' '.join(f'{np.mean([p.mean() for p in P[f]]):+5.1f}' for f in FAM))
    print(b,' | '.join(out))
