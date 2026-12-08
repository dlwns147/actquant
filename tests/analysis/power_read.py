# 12-01 VERDICT POWER CHECK (registered PROJECT.md 12-01 10:38): HELMET at 200 items/task (m_helmet200_a100) + LongBench 16K (full) for
# s0le vs knapsack at 4.548 / 5.155 / 5.357 / 5.762; paired item bootstrap on the 8-family macro; 50-item subset beside it; output types of flipped items.
import os, sys, json, re, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
m = 'Qwen3-8B'; T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rng = np.random.default_rng(0)
S0 = f'save/awq_table/2611231600_{m}_{T}_s0le'; KN = f'save/awq_table/2611101700_{m}_{T}_finals'
FAM = {'Recall': ['H:json_kv'], 'RAG': ['H:kilt_nq', 'H:kilt_triviaqa', 'H:kilt_hotpotqa', 'H:kilt_popqa'], 'Re-rank': ['H:msmarco_rerank_psg'], 'ICL': ['H:icl_trec_coarse', 'H:icl_trec_fine', 'H:icl_banking77', 'H:icl_clinic150'],
       'SDQA': ['L:qasper'], 'Few-shot': ['L:trec', 'L:triviaqa', 'L:samsum'], 'Summ': ['L:qmsum', 'L:multi_news'], 'Code': ['L:lcc', 'L:repobench-p']}
def items(D, i, hd):
    o = {}
    for t in [t for ts in FAM.values() for t in ts]:
        f = f'{D}/{hd}/helmet_{i}_len16384/{t[2:]}.jsonl' if t[0] == 'H' else f'{D}/m_lb16k_a100/longbench_{i}/pred/{t[2:]}.jsonl'
        if not os.path.exists(f): return None
        o[t] = {x['input_sha256']: (100 * float(x['score']), x['generated_tokens'], str(x.get('output', x.get('pred', '')))) for x in map(json.loads, open(f)) if 'score' in x}
    return o
def otype(s):
    s = s.strip()
    if not s: return 'empty'
    w = s.split()
    if len(w) >= 12 and len(set(zip(w, w[1:], w[2:]))) < 0.5 * (len(w) - 2): return 'repeat'
    if re.search(r'\[answer\]|\[.*?\]$', s): return 'placeholder'
    return 'other'
def diff(I0, I1, rs=None):
    ks = {t: sorted(set(I0[t]) & set(I1[t])) for t in I0}
    return np.array([np.mean([np.mean([I1[t][ks[t][j]][0] - I0[t][ks[t][j]][0] for j in (range(len(ks[t])) if rs is None else rs[t])]) for t in ts]) for ts in FAM.values()]), ks
for b, kb, B in ((0, 1, '4.548'), (3, 7, '5.155'), (4, 9, '5.357'), (6, 13, '5.762')):
    for hd in ('m_helmet50_a100', 'm_helmet200_a100'):
        I0, I1 = items(S0, b, hd), items(KN, kb, hd)
        if I0 is None or I1 is None: print(f'{B} {hd}: missing'); continue
        d, ks = diff(I0, I1); bs = np.array([diff(I0, I1, {t: rng.integers(0, len(ks[t]), len(ks[t])) for t in ks})[0].mean() for _ in range(2000)]); lo, hi = np.percentile(bs, [2.5, 97.5])
        nH = int(np.mean([len(ks[t]) for t in ks if t[0] == 'H']))
        print(f'{B} {hd} (HELMET items/task ~{nH}): knapsack - s0le {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] {"REAL" if lo > 0 or hi < 0 else "tie"} | ' + ' '.join(f'{f} {x:+.1f}' for f, x in zip(FAM, d)))
        if hd == 'm_helmet200_a100':
            for f, ts in FAM.items():
                W = {'s0le_only': {}, 'knap_only': {}}; tok = []
                for t in ts:
                    for k in ks[t]:
                        a, c = I0[t][k], I1[t][k]; tok.append(c[1] - a[1])
                        if a[0] > c[0] + 50: W['s0le_only'][otype(c[2])] = W['s0le_only'].get(otype(c[2]), 0) + 1
                        if c[0] > a[0] + 50: W['knap_only'][otype(a[2])] = W['knap_only'].get(otype(a[2]), 0) + 1
                print(f'     {f:8s}: items right only for s0le {sum(W["s0le_only"].values())} (knapsack output types {W["s0le_only"]}), only for knapsack {sum(W["knap_only"].values())} (s0le output types {W["knap_only"]}); mean dtok {np.mean(tok):+.1f}')
