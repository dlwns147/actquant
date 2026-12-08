import json,glob,os,numpy as np,sys
T='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; A='save/awq_table/'
LBT=['qasper','trec','triviaqa','samsum','qmsum','multi_news','lcc','repobench-p']; HT=['json_kv','kilt_nq','kilt_triviaqa','kilt_hotpotqa','kilt_popqa','msmarco_rerank_psg','icl_trec_coarse','icl_trec_fine','icl_banking77','icl_clinic150']
def rows(D,i):
    o={}
    for t in LBT:
        f=f'{D}/m_lb16k_a100/longbench_{i}/pred/{t}.jsonl'
        if os.path.exists(f): o[t]={x['_id']:(x['pred'].strip(),float(x['score'])) for x in map(json.loads,open(f))}
    for t in HT:
        f=f'{D}/m_helmet50_a100/helmet_{i}_len16384/{t}.jsonl'
        if os.path.exists(f): o[t]={x['input_sha256']:(str(x.get('parsed_output',x.get('output'))).strip(),float(x['score'])) for x in map(json.loads,open(f))}
    return o
for m,KN,kf,B in [('Qwen3-8B',f'2611101700_Qwen3-8B_{T}_finals',lambda i:2*i+1,['4.548','4.750','4.953','5.155','5.357','5.559','5.762','5.964','6.165','6.368']),
                  ('Llama-3.1-8B-Instruct',f'2610150100_Llama-3.1-8B-Instruct_{T}_mckpfp16keep',lambda i:i,['4.168','4.347','4.527','4.706','4.886','5.065','5.245','5.424','5.603','5.783'])]:
    fp=rows(glob.glob(A+f'*_{m}_axis_impact')[0],0); S0=A+f'2611030000_{m}_{T}_p2sel_moo4_keep'
    print('==',m,'share of items whose output equals FP16 output (all 18 tasks pooled; and on FP16-right items, share kept right)')
    for i,b in enumerate(B):
        r=[]
        for nm,D,j in [('ours',S0,i),('knap',A+KN,kf(i))]:
            x=rows(D,j); same=[];keep=[]
            for t in fp:
                if t not in x: continue
                for k,(p,s) in fp[t].items():
                    if k in x[t]:
                        same.append(x[t][k][0]==p)
                        if s>=50 or (s>=0.5 and s<=1): keep.append(x[t][k][1]>=s*0.999)
            r.append(f'{nm} same {np.mean(same):.3f} kept {np.mean(keep):.3f} (n {len(same)})')
        print(b,' | '.join(r))
