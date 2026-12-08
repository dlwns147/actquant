# 11-27 interim (not the registered read): HELMET-50 family means of the surprisal-gap picks that have finished, vs s0le and knapsack-FP16
import json, os, numpy as np
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; B_ = 'save/awq_table'
FAM = {'Recall': ['json_kv'], 'RAG': ['kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'kilt_popqa'], 'Re-rank': ['msmarco_rerank_psg'], 'ICL': ['icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150']}
def fam(D, i):
    o = {}
    for f, ts in FAM.items():
        v = []
        for t in ts:
            p = f'{D}/m_helmet50_a100/helmet_{i}_len16384/{t}.jsonl'
            if os.path.exists(p): v += [float(json.loads(l)['score']) for l in open(p) if l.strip()]
        o[f] = 100 * np.mean(v) if v else np.nan
    return o
SG = os.environ.get('ARM_DIR', f'{B_}/2611270330_Qwen3-8B_{T}_sgappick'); S0 = f'{B_}/2611231600_Qwen3-8B_{T}_s0le'; KN = f'{B_}/2611101700_Qwen3-8B_{T}_finals'
for i in range(10):
    if not os.path.exists(f'{SG}/m_helmet50_a100/result_{i}.json'): continue
    a, b, c = fam(SG, i), fam(S0, i), fam(KN, 2 * i + 1)
    print(f'budget idx {i}: ' + ' | '.join(f'{f} S-pick {a[f]:.1f} s0le {b[f]:.1f} knap {c[f]:.1f}' for f in FAM) + f' | HELMET mean {np.nanmean(list(a.values())):.2f} / {np.nanmean(list(b.values())):.2f} / {np.nanmean(list(c.values())):.2f}')
