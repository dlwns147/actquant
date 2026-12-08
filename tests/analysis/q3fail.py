# Qwen3 failure items: ours-side (ours:2-5) vs knapsack-side (knap:2-5) at 5.155 / 5.762; per family mean, and the outputs on items that split the sides
import os,sys,io,contextlib,csv,json,glob,numpy as np,collections
os.chdir('/home1/leesangjun/SJ/actquant/search'); sys.path.insert(0,'/home1/leesangjun/SJ/actquant/twin')
with contextlib.redirect_stdout(io.StringIO()): from keepfix import FAM
P='save/awq_table/2611130100_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_top5'
R=list(csv.DictReader(open(P+'/archs.csv')))
def rec(idx,t):
    f=f'{P}/m_helmet50_a100/helmet_{idx}_len16384/{t[2:]}.jsonl' if t[0]=='H' else f'{P}/m_lb16k_a100/longbench_{idx}/pred/{t[2:]}.jsonl'
    if not os.path.exists(f): return None
    return {x['input_sha256']:x for x in map(json.loads,open(f))}
def sc(t,x): v=float(x['score']); return 100*(v/100 if t=='H:msmarco_rerank_psg' and v>1 else v)
OUTK=None
for b in sys.argv[1:]:
    side={s:[r['idx'] for r in R if r['budget']==b and f':{s}:' in r['who'] and not r['who'].endswith(':1')] for s in ('ours','knap')}
    print('==',b,side)
    for fam,ts in FAM.items():
        fm={s:[] for s in side}; ex=[]
        for t in ts:
            D={s:[rec(i,t) for i in side[s]] for s in side}
            if any(d is None for s in D for d in D[s]): continue
            ks=sorted(set.intersection(*[set(d) for s in D for d in D[s]]))
            for s in side: fm[s].append(np.mean([[sc(t,d[k]) for k in ks] for d in D[s]]))
            for k in ks:
                o=np.mean([sc(t,d[k]) for d in D['ours']]); n=np.mean([sc(t,d[k]) for d in D['knap']])
                if n-o>=50: ex.append((t,k,D['ours'][0][k],D['knap'][0][k]))
        if not fm['ours']: continue
        print(f"{fam:14s} ours {np.mean(fm['ours']):6.2f} knap {np.mean(fm['knap']):6.2f}  split items (knap-ours >= 50) {len(ex)}")
        for t,k,a,c in ex[:3]:
            if OUTK is None: OUTK=[x for x in a if x in('output','pred','prediction','generated','response')]; 
            g=lambda x:str(x.get('output',x.get('pred',x.get('prediction',''))))[:160].replace('\n','|')
            ans=str(a.get('answer',a.get('answers',a.get('gold',''))))[:80]
            print(f"   {t} gold {ans}\n      ours: {g(a)}\n      knap: {g(c)}")
