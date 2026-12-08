# 12-01 read of the ICL PART-SWAP (registered 12-01; rule in PROJECT.md): hybrid - s0le on the trec mean, paired by input_sha256,
# 95 % item bootstrap, recovery fraction of (knapsack - s0le); per hybrid also which wrong labels it shares with s0le / knapsack.
import os, csv, json, numpy as np
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rng = np.random.default_rng(0)
S0 = f'save/awq_table/2611231600_Qwen3-8B_{T}_s0le/m_helmet200_a100'; KN = f'save/awq_table/2611101700_Qwen3-8B_{T}_finals/m_helmet200_a100'
HY = f'save/awq_table/2612011430_Qwen3-8B_{T}_icswap'; TK = ('icl_trec_coarse', 'icl_trec_fine')
def load(f): return {x['input_sha256']: x for x in map(json.loads, open(f))} if os.path.exists(f) else None
rows = list(csv.DictReader(open(HY + '/archs.csv')))
for b, kb, B in (('3', '7', '5.155'), ('6', '13', '5.762')):
    s0 = {t: load(f'{S0}/helmet_{b}_len16384/{t}.jsonl') for t in TK}; kn = {t: load(f'{KN}/helmet_{kb}_len16384/{t}.jsonl') for t in TK}
    for r in [r for r in rows if r['budget'] == B]:
        hy = {t: load(f'{HY}/m_helmet200_a100/helmet_{r["idx"]}_len16384/{t}.jsonl') for t in TK}
        if any(v is None for v in hy.values()): print(f'{B} {r["part"]}: missing'); continue
        ks = {t: sorted(set(s0[t]) & set(kn[t]) & set(hy[t])) for t in TK}
        def m(D, idx=None): return np.mean([np.mean([D[t][ks[t][j]]['score'] for j in (range(len(ks[t])) if idx is None else idx[t])]) for t in TK]) * 100
        d = m(hy) - m(s0); g = m(kn) - m(s0)
        bs = []
        for _ in range(2000):
            idx = {t: rng.integers(0, len(ks[t]), len(ks[t])) for t in TK}; bs.append(m(hy, idx) - m(s0, idx))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        agree = {t: (np.mean([hy[t][k]['parsed_output'].strip() == s0[t][k]['parsed_output'].strip() for k in ks[t]]), np.mean([hy[t][k]['parsed_output'].strip() == kn[t][k]['parsed_output'].strip() for k in ks[t]])) for t in TK}
        per = ' '.join(f'{t[4:]} s0le {100*np.mean([s0[t][k]["score"] for k in ks[t]]):.1f} hyb {100*np.mean([hy[t][k]["score"] for k in ks[t]]):.1f} knap {100*np.mean([kn[t][k]["score"] for k in ks[t]]):.1f} (label agree s0le {agree[t][0]:.2f} knap {agree[t][1]:.2f})' for t in TK)
        print(f'{B} swap {r["part"]:4s} mem {r["memory_gib"]}: hybrid - s0le {d:+.2f} [{lo:+.2f}, {hi:+.2f}] of gap {g:+.2f} -> recovery {d / g:+.2f} {"CARRIES" if lo > 0 and d >= 0.5 * g else ""} | {per}')
