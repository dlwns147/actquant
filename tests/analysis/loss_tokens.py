# 11-30 TOKEN-LEVEL READ OF THE QWEN3 LOSS CELLS (5.155 = b3, 5.762 = b6) vs the knapsack: per task, items flipped (ours worse / better),
# answer-length shift, 'unanswerable' / refusal rate, empty / format failures, and sample flipped answers. Verdict data, diagnosis only.
import os, sys, json, collections, numpy as np
sys.path.insert(0, '.')
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; m = 'Qwen3-8B'; O = f'save/awq_table/2611231600_{m}_{T}_s0le'; K = f'save/awq_table/2611101700_{m}_{T}_finals'
TASKS = ['H:json_kv', 'H:kilt_nq', 'H:kilt_triviaqa', 'H:kilt_hotpotqa', 'H:kilt_popqa', 'H:msmarco_rerank_psg', 'H:icl_trec_coarse', 'H:icl_trec_fine', 'H:icl_banking77', 'H:icl_clinic150', 'L:qasper', 'L:trec', 'L:triviaqa', 'L:samsum', 'L:qmsum', 'L:multi_news', 'L:lcc', 'L:repobench-p']
def load(D, i, t):
    f = f'{D}/m_helmet50_a100/helmet_{i}_len16384/{t[2:]}.jsonl' if t[0] == 'H' else f'{D}/m_lb16k_a100/longbench_{i}/pred/{t[2:]}.jsonl'
    return {x['input_sha256']: x for x in map(json.loads, open(f)) if 'score' in x}
out = lambda x: str(x.get('parsed_output') or x.get('pred') or x.get('output') or '').strip()
for b, kb in ((3, 7), (6, 13)):
    print(f'===== budget b{b}: ours (s0le row {b}) vs knapsack (finals row {kb})')
    for t in TASKS:
        A, B = load(O, b, t), load(K, kb, t); ks = sorted(set(A) & set(B)); sa = np.array([float(A[k]['score']) for k in ks]); sb = np.array([float(B[k]['score']) for k in ks])
        worse = [k for k, x, y in zip(ks, sa, sb) if x < y - 1e-9]; better = [k for k, x, y in zip(ks, sa, sb) if x > y + 1e-9]
        la = np.mean([np.log(int(A[k]['generated_tokens']) + 1) - np.log(int(B[k]['generated_tokens']) + 1) for k in ks])
        un = lambda S: np.mean(['unanswerable' in out(S[k]).lower() or 'not mentioned' in out(S[k]).lower() or 'cannot' in out(S[k]).lower() for k in ks])
        em = lambda S: np.mean([len(out(S[k])) == 0 for k in ks])
        print(f'  {t:22s} n {len(ks):3d} | ours worse {len(worse):3d} better {len(better):3d} | mean score ours-knap {100 * (sa.mean() - sb.mean()):+.1f} | ln len ours/knap {la:+.3f} | unanswerable-like {un(A):.2f}/{un(B):.2f} | empty {em(A):.2f}/{em(B):.2f}')
        if t in ('H:kilt_hotpotqa', 'L:qasper', 'H:json_kv', 'H:icl_trec_coarse', 'H:kilt_nq') and worse:
            for k in worse[:3]: print(f'      ours: {out(A[k])[:70]!r} | knap: {out(B[k])[:70]!r}')
