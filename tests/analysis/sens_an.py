import glob,csv,sys,json,numpy as np
from scipy.stats import spearmanr
exec(open('h12_judge.py').read().split('for m,res in HP.items()')[0])
for m in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
    S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]; P=glob.glob(f'save/awq_table/2611182100_{m}_{TAG}_sens')[0]
    R=list(csv.DictReader(open(P+'/archs.csv'))); RJ={}; RP={}
    for f in glob.glob(f'save/awq_table/2611182100_sensJ/{m}/shard*.jsonl'):
        for x in map(json.loads,open(f)): RJ[x['id']]=x
    for f in glob.glob(f'save/awq_table/2611182100_sensJP/{m}/shard*.jsonl'):
        for x in map(json.loads,open(f)): RP[x['id']]=x
    rd=lambda i:dict(J=np.log(np.mean(RJ[i]['J'])),La=np.log(np.mean(RJ[i]['La'])),Ld=np.log(np.mean(RJ[i]['Ld'])),JP=np.log(np.mean(RP[i]['jpre'])))
    rows=[]
    for b in sorted({r['budget'] for r in R},key=float):
        s0=load(S0P,H,L,int([r for r in R if r['budget']==b][0]['s0_idx'])); r0=rd(f'S0:{b}')
        for r in [r for r in R if r['budget']==b]:
            x=load(P,H,L,int(r['idx'])); Pd=per(x,s0)
            if len(Pd)<8: continue
            fam={f:float(np.mean([p.mean() for p in Pp])) for f,Pp in Pd.items()}; ri=rd(f"sens:{b}:{r['move']}")
            rows.append(dict(b=b,mv=r['move'],fam=fam,mac=np.mean(list(fam.values())),**{k:ri[k]-r0[k] for k in r0}))
    print('==',m,len(rows),'complete moves; macro and per-family effects vs our pick, reading deltas (lower = predicted better)')
    for x in rows: print(f"{x['b']} {x['mv']:12s} macro {x['mac']:+5.2f} | "+' '.join(f'{f[:4]} {v:+5.1f}' for f,v in x['fam'].items())+f" | dJ {x['J']:+.3f} dJP {x['JP']:+.3f} dLa {x['La']:+.3f}")
    print('Spearman(-reading delta, family effect) over moves:')
    for f in ['macro']+list(FAM):
        y=[x['mac'] if f=='macro' else x['fam'][f] for x in rows]
        print(f'  {f:14s} '+' '.join(f"{k} {spearmanr([-x[k] for x in rows],y)[0]:+.2f}" for k in ['J','JP','La','Ld']))
