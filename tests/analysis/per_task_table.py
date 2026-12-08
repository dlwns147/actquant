# 12-01 per-TASK view (user: 'you are just considering averaged score not all tasks'): knapsack - s0le per task at the four power-check budgets,
# HELMET-200 + LongBench 16K, common unique hashes, paired bootstrap 95 % CI, Holm over the 18 tasks within each budget.
import json, numpy as np
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rng = np.random.default_rng(0)
S0 = f'save/awq_table/2611231600_Qwen3-8B_{T}_s0le'; KN = f'save/awq_table/2611101700_Qwen3-8B_{T}_finals'
TK = ['H:json_kv', 'H:kilt_nq', 'H:kilt_triviaqa', 'H:kilt_hotpotqa', 'H:kilt_popqa', 'H:msmarco_rerank_psg', 'H:icl_trec_coarse', 'H:icl_trec_fine', 'H:icl_banking77', 'H:icl_clinic150',
      'L:qasper', 'L:trec', 'L:triviaqa', 'L:samsum', 'L:qmsum', 'L:multi_news', 'L:lcc', 'L:repobench-p']
def load(D, i, t):
    f = f'{D}/m_helmet200_a100/helmet_{i}_len16384/{t[2:]}.jsonl' if t[0] == 'H' else f'{D}/m_lb16k_a100/longbench_{i}/pred/{t[2:]}.jsonl'
    return {x['input_sha256']: 100 * float(x['score']) for x in map(json.loads, open(f)) if 'score' in x}
for b, kb, B in ((0, 1, '4.548'), (3, 7, '5.155'), (4, 9, '5.357'), (6, 13, '5.762')):
    rows = []
    for t in TK:
        a, k = load(S0, b, t), load(KN, kb, t); ks = sorted(set(a) & set(k)); d = np.array([k[x] - a[x] for x in ks])
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]); lo, hi = np.percentile(bs, [2.5, 97.5])
        p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); rows.append((t, np.mean([a[x] for x in ks]), np.mean([k[x] for x in ks]), d.mean(), lo, hi, p, len(ks)))
    order = sorted(range(len(rows)), key=lambda i: rows[i][6]); adj = [0] * len(rows); run = 0
    for r_, i in enumerate(order): run = max(run, min(1, (len(rows) - r_) * rows[i][6])); adj[i] = run
    print(f'== {B} GiB: knapsack - s0le per task (s0le / knapsack / diff [95% CI], Holm p over 18 tasks)')
    for (t, sa, sk, d, lo, hi, p, n), q in zip(rows, adj):
        print(f'  {t[2:]:20s} n{n:4d}  {sa:6.1f} {sk:6.1f}  {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]  Holm p {q:.3f}{"  *" if q < 0.05 else ""}')
