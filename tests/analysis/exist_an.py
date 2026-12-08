# REGISTERED 11-21 21:3x existence test: does any config at a budget match the knapsack on the 8 families AND ours on long generation?
# Configs per budget (Qwen3): S0 (ours), knapsack, top-5 rank-2 ours / knapsack. 8-family macro paired vs knapsack (item CI); long generation =
# MATH-500 thinking (50) and LongGenBench lgb:30, paired vs S0 (item CI). Dominates iff 8-fam CI upper >= 0 vs knapsack AND long-gen CI upper >= 0 vs S0 on
# both long-gen sets (non-inferior on both sides), with the point estimate >= 0 on at least one side.
import os,sys,json,csv,glob,numpy as np
exec(open('tests/analysis/h12_judge.py').read().split('for m,res in HP.items()')[0])
m='Qwen3-8B'; OD=f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep'; KD=f'save/awq_table/2611101700_{m}_{TAG}_finals'; PD=f'save/awq_table/2611130100_{m}_{TAG}_top5'
P5=list(csv.DictReader(open(PD+'/archs.csv'))); rg2=np.random.default_rng(0)
def lg(D,sub,i,s):
    f=glob.glob(f'{D}/{sub}/longgen_{i}/{s}_s0_n*.jsonl')
    return {x['input_sha256']:float(x['score']) for x in map(json.loads,open(f[0]))} if f else None
def pdiff(a,b):
    if a is None or b is None: return None
    k=sorted(set(a)&set(b)); d=np.array([a[x]-b[x] for x in k])*100
    bs=[d[rg2.integers(len(d),size=len(d))].mean() for _ in range(2000)]; return d.mean(),np.percentile(bs,2.5),np.percentile(bs,97.5)
for b,io,ik in [('4.750',1,3),('4.953',2,5),('5.155',3,7),('5.762',6,13)]:
    kn8=load(KD,H,L,ik); s0m=lg(OD,'m_lgv2_a100',io,'math500'); s0g=lg(OD,'m_lgb_h200',io,'lgb_30')
    cands=[('S0',OD,io,'m_lgv2_a100','m_lgb_h200'),('knap',KD,ik,'m_lgv2_a100','m_lgb_h200')]+[(r['who'],PD,int(r['idx']),'m_lgv2_a100','m_lgv2_a100') for r in P5 if r['budget']==b and r['who'].split(':')[1] in('ours','knap') and r['who'].endswith(':2')]
    print('==',b)
    for nm,D,i,sm,sg in cands:
        x8=load(D,H,L,i); P=per(x8,kn8) if nm!='knap' else None
        f8=(mac(P),) if P and len(P)==8 else None
        if P and len(P)==8:
            bs=[mac(P,{f:[rg2.integers(len(p),size=len(p)) for p in Pp] for f,Pp in P.items()}) for _ in range(1000)]; f8=(mac(P),np.percentile(bs,2.5),np.percentile(bs,97.5))
        dm=pdiff(lg(D,sm,i,'math500'),s0m) if nm!='S0' else (0,0,0); dg=pdiff(lg(D,sg,i,'lgb_30'),s0g) if nm!='S0' else (0,0,0)
        fmt=lambda t: 'n/a' if t is None else (f'{t[0]:+.1f} [{t[1]:+.1f},{t[2]:+.1f}]' if len(t)==3 else f'{t[0]:+.1f}')
        dom=None
        if nm!='knap' and f8 and len(f8)==3 and dm and dg: dom=f8[2]>=0 and dm[2]>=0 and dg[2]>=0 and (f8[0]>=0 or (dm[0]>=0 and dg[0]>=0))
        print(f'   {nm:14s} 8-fam vs knap {fmt(f8) if nm!="knap" else "(ref)"} | MATH vs S0 {fmt(dm)} | lgb vs S0 {fmt(dg)} | dominates {dom}')
