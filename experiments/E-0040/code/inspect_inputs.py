import json, csv
R='/login2-data/leesangjun/SJ/actquant/search/save/awq_table'
for d in ['bo3/Llama-3.1-8B-Instruct_eps_moo4_keep','bo3/Qwen3-8B_elites_genome']:
    S=json.load(open(f'{R}/{d}/iter_200.stats')); H=json.load(open(f'{R}/{d}/iter_history.json'))
    print(d, list(S.keys()), {k:(type(v).__name__, (len(v) if hasattr(v,'__len__') else v)) for k,v in S.items() if k!='archive'})
    A=S['archive']; print(' n', len(A), 'row len', len(A[0]), [type(x).__name__ for x in A[0]], A[0][1:], 'arch keys', list(A[0][0].keys()), {k:list(v.keys()) if isinstance(v,dict) else len(v) for k,v in A[0][0].items()})
    print(' qkeys', {k:(type(v).__name__, len(v)) for k,v in A[0][0]['q'].items()}, 'w sample', {k:v[:3] for k,v in A[0][0]['q']['w'].items()}, 'k', A[0][0]['q']['k'][:3])
    print(' proto', json.dumps(S.get('protocol'))[:600])
    es=S.get('elite_search'); print(' elite_search', json.dumps(es)[:1500] if es else None)
    ks=sorted(H.keys(), key=lambda x:int(x) if x.isdigit() else -1); print(' hist keys n', len(ks), ks[:3], ks[-3:], 'entry keys', list(H[ks[-1]].keys()))
    print(' entry1', {k:(v if not isinstance(v,(list,dict)) else type(v).__name__+str(len(v))) for k,v in H[ks[0]].items()})
    na=[H[k].get('n_archive') for k in ks]; print(' n_archive first', na[:5], 'last', na[-5:])
    import numpy as np; d_=np.diff([x for x in na if x is not None]); print(' diffs uniq', np.unique(d_, return_counts=True))
r=list(csv.DictReader(open(f'{R}/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv')))
print(r[0].keys()); print([(x['budget'], x.get('memory_gib'), x.get('j')) for x in r])
