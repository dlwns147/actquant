# 11-25 held-out read of the registered selection model (Qwen3): RULER 16K of the prbf picks vs the s0le picks at the same budget,
# paired items, family macro (4 families), 95 % CI by item bootstrap within task (2,000 draws). Usage: python3 tests/analysis/selm_ruler_read.py
import json, csv, os, numpy as np
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; m = 'Qwen3-8B'
FAM = {'retrieval': [f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')],
       'tracing': ['ruler_vt'], 'aggregation': ['ruler_cwe', 'ruler_fwe'], 'qa': ['ruler_qa_squad', 'ruler_qa_hotpot']}
key = lambda a: json.dumps(json.loads(a), sort_keys=True); Z = {}
DIRS = [f'save/awq_table/{x}' for x in (f'2611250200_{m}_{T}_selm_prbf', f'2611231600_{m}_{T}_s0le', f'2611241930_{m}_{T}_nvbed', f'2611250100_{m}_{T}_dopt')]
for D in DIRS:                                                # arch -> first existing RULER file (same GPU type, same seed)
    for r in csv.DictReader(open(D + '/archs.csv')):
        f = f'{D}/m_ruler16k_pro/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl'
        if os.path.exists(f): Z.setdefault(key(r['arch_json']), f)
def items(a):
    f = Z.get(key(a)); o = {}
    if f:
        for x in map(json.loads, open(f)): o.setdefault(x['task'], {})[x['input_sha256']] = 100 * float(x['score'])
    return o if o and all(t in o for ts in FAM.values() for t in ts) else None
rg = np.random.default_rng(0)
P, S = [list(csv.DictReader(open(D + '/archs.csv'))) for D in DIRS[:2]]
for p, s in zip(P, S):
    X, Y = items(p['arch_json']), items(s['arch_json'])
    if key(p['arch_json']) == key(s['arch_json']): print(f'  {p["budget"]}: same config'); continue
    if not X or not Y: print(f'  {p["budget"]}: prbf {"ok" if X else "n/a"} s0le {"ok" if Y else "n/a"}'); continue
    mac = lambda Q: np.mean([np.mean([np.mean(list(Q[t].values())) for t in ts]) for ts in FAM.values()])
    D_ = [[np.array([X[t][h] - Y[t][h] for h in sorted(set(X[t]) & set(Y[t]))]) for t in ts] for ts in FAM.values()]
    bs = [np.mean([np.mean([d[rg.integers(len(d), size=len(d))].mean() for d in F]) for F in D_]) for _ in range(2000)]
    print(f'  {p["budget"]}: prbf {mac(X):.1f} s0le {mac(Y):.1f} | diff {mac(X) - mac(Y):+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] | n items {sum(len(d) for F in D_ for d in F)} | '
          + ' '.join(f'{k} {np.mean([d.mean() for d in F]):+.1f}' for k, F in zip(FAM, D_)))
