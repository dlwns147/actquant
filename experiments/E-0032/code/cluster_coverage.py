"""Coverage of E-0001's question-cluster map (round1) over E-0032's retained verdict rows (HELMET by input_sha256, LongBench by _id)."""
import json, collections, sys
SEARCH = '/login2-data/leesangjun/SJ/actquant/search'
CM = json.load(open('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0001/results/round1/cluster_map.json'))
man = json.load(open('results/manifest.json'))['eligible']
TASKS = ['H:json_kv','H:kilt_nq','H:kilt_triviaqa','H:kilt_hotpotqa','H:kilt_popqa','H:msmarco_rerank_psg','H:icl_trec_coarse','H:icl_trec_fine','H:icl_banking77','H:icl_clinic150','L:qasper','L:trec','L:triviaqa','L:samsum','L:qmsum','L:multi_news','L:lcc','L:repobench-p']
cov = collections.defaultdict(lambda: [0, 0]); hashes_per_id = collections.defaultdict(set); keys = collections.defaultdict(set)
for c in man:
    D, i = f"{SEARCH}/{c['dir']}", c['idx']
    for t in TASKS:
        f = f'{D}/m_helmet50_a100/helmet_{i}_len16384/{t[2:]}.jsonl' if t[0] == 'H' else f'{D}/m_lb16k_a100/longbench_{i}/pred/{t[2:]}.jsonl'
        for x in map(json.loads, open(f)):
            if 'score' not in x: continue
            if t[0] == 'H': k = CM['helmet_hash'].get(x['input_sha256']); k = k[1] if k else None; hashes_per_id[(t, x['id'], x['i'])].add(x['input_sha256'])
            else: k = CM['lb_id'].get(x['_id']); hashes_per_id[(t, x['_id'])].add(x['input_sha256'])
            cov[t][0] += k is not None; cov[t][1] += 1
            if k: keys[t].add(k)
for t in TASKS: print(t, 'mapped', cov[t], 'distinct clusters', len(keys[t]))
print('trec coarse/fine shared clusters', len(keys['H:icl_trec_coarse'] & keys['H:icl_trec_fine']))
print('L:trec vs H:trec shared', len({k.split('|',1)[1] for k in keys['L:trec']} & {k.split('|',1)[1] for k in keys['H:icl_trec_coarse']}))
print('L:triviaqa vs H:kilt_triviaqa shared', len({k.split('|',1)[1] for k in keys['L:triviaqa']} & {k.split('|',1)[1] for k in keys['H:kilt_triviaqa']}))
multi = sum(len(v) > 1 for v in hashes_per_id.values()); print('row ids with >1 prompt hash across configs', multi, 'of', len(hashes_per_id))
print('sample L keys', list(keys['L:trec'])[:2], list(keys['L:qasper'])[:2])
