# Long generation (lgv2): ours vs knapsack per budget, paired items, bootstrap CI of the difference; truncation and length shown
import json,glob,os,numpy as np
T='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rg=np.random.default_rng(0)
CASES=[('Qwen3-8B',f'2611030000_Qwen3-8B_{T}_p2sel_moo4_keep',f'2611101700_Qwen3-8B_{T}_finals',[(1,3,'4.750'),(2,5,'4.953'),(3,7,'5.155'),(6,13,'5.762')],['lp_tom_tracking_0.5k','math500']),
       ('Llama-3.1-8B-Instruct',f'2611030000_Llama-3.1-8B-Instruct_{T}_p2sel_moo4_keep',f'2610150100_Llama-3.1-8B-Instruct_{T}_mckpfp16keep',[(0,0,'4.168'),(1,1,'4.347'),(2,2,'4.527'),(3,3,'4.706')],['math500'])]
def rows(d,i,s):
    f=glob.glob(f'save/awq_table/{d}/m_lgv2_a100/longgen_{i}/{s}_s0_n50.jsonl')
    if not f: return None
    R={x['input_sha256']:x for x in map(json.loads,open(f[0]))}
    return R if len(R)>=50 else None
for m,OD,KD,B,S in CASES:
    print('==',m,'ours - knapsack (50 items; score %, truncated %, mean generated tokens)')
    for io,ik,b in B:
        for s in S:
            a,c=rows(OD,io,s),rows(KD,ik,s)
            if a is None or c is None: print(f'  {b} {s:22s} pending'); continue
            ks=sorted(set(a)&set(c)); d=np.array([100*(a[k]['score']-c[k]['score']) for k in ks])
            bs=[d[rg.integers(len(d),size=len(d))].mean() for _ in range(4000)]; lo,hi=np.percentile(bs,[2.5,97.5])
            f=lambda R:(100*np.mean([R[k]['score'] for k in ks]),100*np.mean([R[k]['truncated'] for k in ks]),np.mean([R[k]['generated_tokens'] for k in ks]))
            oa,ka=f(a),f(c)
            print(f'  {b} {s:22s} ours {oa[0]:5.1f} (trunc {oa[1]:4.0f}%, {oa[2]:6.0f} tok)  knap {ka[0]:5.1f} (trunc {ka[1]:4.0f}%, {ka[2]:6.0f} tok)  diff {d.mean():+5.1f} [{lo:+.1f}, {hi:+.1f}]')
