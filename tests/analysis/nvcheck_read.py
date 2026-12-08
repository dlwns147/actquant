# 11-24 REGISTERED NON-VERDICT VISIBILITY CHECK (PROJECT.md): per budget, ours (s0le) minus knapsack-FP16 on the 8 NON-verdict families
# (RULER 16K seed 0, LongBench narrativeqa / multifieldqa_en / gov_report, LongBench-E hotpotqa / 2wikimqa / passage_*), paired items,
# family macro with equal weight; 95 % CI by item bootstrap (2,000 draws, items resampled within each task). Usage: python3 tests/analysis/nvcheck_read.py
import os, json, glob, csv, numpy as np
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; AD = f'save/awq_table/2611241700_Qwen3-8B_{T}_nvcheck'
FAM = {'RULER retrieval': ('ruler', [f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')]),
       'RULER tracing': ('ruler', ['ruler_vt']), 'RULER aggregation': ('ruler', ['ruler_cwe', 'ruler_fwe']),
       'RULER QA': ('ruler', ['ruler_qa_squad', 'ruler_qa_hotpot']),
       'LB single-doc QA': ('lb', ['narrativeqa', 'multifieldqa_en']), 'LB summarization': ('lb', ['gov_report']),
       'LBE multi-doc QA': ('lbe', ['hotpotqa', '2wikimqa']), 'LBE synthetic': ('lbe', ['passage_count', 'passage_retrieval_en'])}
SUB = {'ruler': '../2611241930_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_nvbed/m_ruler16k_pro', 'lb': 'm_lbnv_pro', 'lbe': 'm_lbenv_pro'}
def items(kind, idx):
    o = {}
    if kind == 'ruler':
        for f in glob.glob(f'{AD}/{SUB[kind]}/ruler_{idx}_len16384_s50/per_example_s0.jsonl'):
            for x in map(json.loads, open(f)): o.setdefault(x['task'], {})[x['input_sha256']] = 100 * float(x['score'])
    else:
        d = f'{AD}/{SUB[kind]}/longbench_{idx}/pred' if kind == 'lb' else f'{AD}/{SUB[kind]}/longbench_e_{idx}/pred_e'
        for f in glob.glob(d + '/*.jsonl'):
            R = [json.loads(l) for l in open(f)]
            if R and all('score' in x for x in R): o[os.path.basename(f)[:-6]] = {x['input_sha256']: 100 * float(x['score']) for x in R}
    return o
R = list(csv.DictReader(open(AD + '/archs.csv'))); rg = np.random.default_rng(0)
for k in range(0, len(R), 2):
    a, b = int(R[k]['idx']), int(R[k + 1]['idx']); line = f"  {R[k]['budget']}:"; fams = []
    for fam, (kind, ts) in FAM.items():
        X, Y = items(kind, a), items(kind, b)
        if not all(t in X and t in Y for t in ts): line += f' {fam} n/a |'; continue
        D = [np.array([X[t][h] - Y[t][h] for h in sorted(set(X[t]) & set(Y[t]))]) for t in ts]; fams.append(D)
        line += f' {fam} {np.mean([d.mean() for d in D]):+.2f} |'
    if fams:
        mac = np.mean([np.mean([d.mean() for d in D]) for D in fams])
        bs = [np.mean([np.mean([d[rg.integers(len(d), size=len(d))].mean() for d in D]) for D in fams]) for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        line += f' MACRO ours - knapsack {mac:+.2f} [{lo:+.2f}, {hi:+.2f}] ({len(fams)}/8 families)'
    print(line)
