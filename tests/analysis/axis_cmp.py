import json,csv,glob,sys,numpy as np
m=sys.argv[1]; Q=m.startswith('Qwen'); T='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
KN=glob.glob(f'save/awq_table/2611101700_{m}_{T}_finals')[0] if Q else glob.glob(f'save/awq_table/2610150100_{m}_{T}_mckpfp16keep')[0]
S0P=glob.glob(f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep')[0]
def ax(a):
    w=a['q']['w']; at=np.mean([b for k,v in w.items() if 'self_attn' in k for b in v]); ml=np.mean([b for k,v in w.items() if 'mlp' in k for b in v])
    kb=np.mean([x[0] for x in a['q']['k']]); vb=np.mean([x[0] for x in a['q']['v']]); kg=np.mean([x[1] for x in a['q']['k']]); vg=np.mean([x[1] for x in a['q']['v']])
    return [at,ml,kb,vb,kg,vg,np.mean(a['p']['k']),np.mean(a['p']['v'])]
kr=list(csv.DictReader(open(KN+'/archs.csv'))); sr=list(csv.DictReader(open(S0P+'/archs.csv')))
C={c['id']:c['arch'] for c in json.load(open(f'../twin/srpick_plan_{m}.json'))['configs']}
print('cols: attnW mlpW Kb Vb Kg Vg pK pV')
for i,r in enumerate(sr):
    k=kr[2*i+1 if Q else i]; b=r['budget']
    cs=np.array([ax(a) for cid,a in C.items() if cid.startswith(b+':')]) if any(c.startswith(b+':') for c in C) else None
    print(b,'knap',np.round(ax(json.loads(k['arch_json'])),2),'cur',np.round(ax(json.loads(r['arch_json'])),2), 'cand range attnW %.2f-%.2f Kb %.2f-%.2f Vb %.2f-%.2f'%(cs[:,0].min(),cs[:,0].max(),cs[:,2].min(),cs[:,2].max(),cs[:,3].min(),cs[:,3].max()) if cs is not None else '')
