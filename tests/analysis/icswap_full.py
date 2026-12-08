# 12-01: full 8-family verdict of the MLP-W part-swap hybrids (icswap rows 1 = 5.155, 5 = 5.762) vs s0le and vs knapsack (rule in PROJECT.md).
import os, json, re, numpy as np
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rng = np.random.default_rng(0)
S0 = f'save/awq_table/2611231600_Qwen3-8B_{T}_s0le'; KN = f'save/awq_table/2611101700_Qwen3-8B_{T}_finals'; HY = f'save/awq_table/2612011430_Qwen3-8B_{T}_icswap'
FAM = {'Recall': ['H:json_kv'], 'RAG': ['H:kilt_nq', 'H:kilt_triviaqa', 'H:kilt_hotpotqa', 'H:kilt_popqa'], 'Re-rank': ['H:msmarco_rerank_psg'], 'ICL': ['H:icl_trec_coarse', 'H:icl_trec_fine', 'H:icl_banking77', 'H:icl_clinic150'],
       'SDQA': ['L:qasper'], 'Few-shot': ['L:trec', 'L:triviaqa', 'L:samsum'], 'Summ': ['L:qmsum', 'L:multi_news'], 'Code': ['L:lcc', 'L:repobench-p']}
def path(D, i, t, hy):
    if t[0] == 'L': return f'{D}/m_lb16k_a100/longbench_{i}/pred/{t[2:]}.jsonl'
    if hy and 'trec' not in t: return f'{D}/m_helmet200r_a100/helmet_{i}_len16384/{t[2:]}.jsonl'
    return f'{D}/m_helmet200_a100/helmet_{i}_len16384/{t[2:]}.jsonl'
def items(D, i, hy=False):
    o = {}
    for t in [t for ts in FAM.values() for t in ts]:
        f = path(D, i, t, hy)
        if not os.path.exists(f): print('missing', f); return None
        o[t] = {x['input_sha256']: (100 * float(x['score']), x['generated_tokens']) for x in map(json.loads, open(f)) if 'score' in x}
    return o
def cmp(I0, I1, nm):
    ks = {t: sorted(set(I0[t]) & set(I1[t])) for t in I0}
    f = lambda rs: np.array([np.mean([np.mean([I1[t][ks[t][j]][0] - I0[t][ks[t][j]][0] for j in rs[t]]) for t in ts]) for ts in FAM.values()])
    d = f({t: range(len(ks[t])) for t in ks}); bs = [f({t: rng.integers(0, len(ks[t]), len(ks[t])) for t in ks}).mean() for _ in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
    dt = {fm: np.mean([I1[t][k][1] - I0[t][k][1] for t in ts for k in ks[t]]) for fm, ts in FAM.items()}
    print(f'  {nm}: {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] | ' + ' '.join(f'{fm} {x:+.1f}' for fm, x in zip(FAM, d)) + ' | dtok ' + ' '.join(f'{fm} {v:+.1f}' for fm, v in dt.items()))
for b, kb, h, B in (('3', '7', '1', '5.155'), ('6', '13', '5', '5.762')):
    I0, IK, IH = items(S0, b), items(KN, kb), items(HY, h, True)
    if None in (I0, IK, IH): continue
    print('==', B); cmp(I0, IH, 'MLP-W hybrid - s0le'); cmp(IK, IH, 'MLP-W hybrid - knapsack'); cmp(I0, IK, 'knapsack - s0le')
