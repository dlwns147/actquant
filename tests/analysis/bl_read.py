import json,glob,numpy as np,sys
for m in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
    R={}
    for f in glob.glob(f'save/awq_table/2611180500_benchlayer/{m}/shard*.jsonl'):
        for x in map(json.loads,open(f)): R[x['id']]=x['rows']
    print('==',m, sorted(R))
    for cid in sorted(R):
        rows=R[cid]
        for fam in ['LB','HELMET','GOV']:
            rr=[r for r in rows if r['fam']==fam]; nl=len(rr[0]['E']['ans'])
            med=lambda sp: np.median(np.array([r['E'][sp] for r in rr]),0)
            a=med('ans'); c=med('ctx'); q=med('qt')
            print(f"{cid:11s} {fam:6s} JSD {np.mean([r['jsd'] for r in rr]):.4f} flip {np.mean([r['flip'] for r in rr]):.3f} | median E ans L/4,L/2,3L/4,last {a[nl//4]:.3f} {a[nl//2]:.3f} {a[3*nl//4]:.3f} {a[-1]:.3f} | qt {q[nl//2]:.3f} {q[-1]:.3f} | ctx {c[nl//2]:.3f} {c[-1]:.3f} | max-item ans mid {max(r['E']['ans'][nl//2] for r in rr):.1f}")
