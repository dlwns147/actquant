import glob,csv,json,numpy as np
from scipy.stats import spearmanr
exec(open('h12_judge.py').read().split('for m,res in HP.items()')[0])
m='Qwen3-8B'; S=f'save/awq_table/2611130100_{m}_{TAG}_top5'; R=list(csv.DictReader(open(S+'/archs.csv')))
fp=load(glob.glob(f'save/awq_table/*_{m}_axis_impact')[0],H,L,0)
BT={}
for f in glob.glob('save/awq_table/2611180900_benchtokT5/Qwen3-8B/shard*.jsonl'):
    for x in map(json.loads,open(f)): BT[x['id']]=x['rows']
def mac(x):
    if not all(t in x for ts in FAM.values() for t in ts): return None
    return np.mean([np.mean([np.mean([x[t][k]-fp[t][k] for k in set(x[t])&set(fp[t])]) for t in ts]) for f,ts in FAM.items()])
# FP16-right item keys from FP16 rows
import os
def fpright(task):
    D=glob.glob(f'save/awq_table/*_{m}_axis_impact')[0]
    if task=='qasper': return {x['_id'] for x in map(json.loads,open(f'{D}/m_lb16k_a100/longbench_0/pred/qasper.jsonl')) if float(x['score'])>=0.5}
    return {x['i'] for x in map(json.loads,open(f'{D}/m_helmet50_a100/helmet_0_len16384/{task}.jsonl')) if (float(x['score'])/100 if float(x['score'])>1 else float(x['score']))>=0.5}
FR={t:fpright(t) for t in ['qasper','icl_trec_coarse','icl_banking77','msmarco_rerank_psg']}
def onset(rows,tasks):
    v=[r['jsd_t'][0] for r in rows if r['task'] in tasks and ((r['key'] in FR[r['task']]) if r['task']=='qasper' else (int(r['key']) in FR[r['task']]))]
    return np.mean(v)
for b in ['5.155','5.762']:
    rr=[r for r in R if r['budget']==b and 'top5:'+r['who'] in BT]
    X=[(r['who'].split(':',1)[1], mac(load(S,H,L,int(r['idx'])) or {}), onset(BT['top5:'+r['who']],['qasper','icl_trec_coarse','icl_banking77']), np.mean([x['jsd'] for x in BT['top5:'+r['who']]])) for r in rr]
    X=[x for x in X if x[1] is not None]
    for w,s,o,j in sorted(X): print(b,f'{w:8s} macro {s:+.2f} onsetJSD {o:.4f} answer-mean JSD {j:.4f}')
    a=np.array([x[1] for x in X]); o=np.array([x[2] for x in X]); ours=np.array([':ours:' in ('x:'+x[0]+':') or x[0].startswith('ours') for x in X])
    print(b,'Spearman(macro, -onset) all 10',round(spearmanr(a,-o)[0],2),'| ours only',round(spearmanr(a[ours],-o[ours])[0],2),'| knap only',round(spearmanr(a[~ours],-o[~ours])[0],2))
