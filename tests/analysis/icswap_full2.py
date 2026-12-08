# 12-01 full 8-family verdict of the MLP-W hybrids, v2 (Codex R3 C4): per budget ONE common item set over s0le / knapsack / hybrid (unique
# input hashes, duplicate scores asserted consistent, missing counts printed), ONE joint cluster bootstrap for all contrasts; macro and
# macro-without-ICL (diagnostic only); per-family generated-token deltas and output types of flipped items.
import os, json, re, numpy as np
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rng = np.random.default_rng(0); NB = 2000
S0 = f'save/awq_table/2611231600_Qwen3-8B_{T}_s0le'; KN = f'save/awq_table/2611101700_Qwen3-8B_{T}_finals'; HY = f'save/awq_table/2612011430_Qwen3-8B_{T}_icswap'
FAM = {'Recall': ['H:json_kv'], 'RAG': ['H:kilt_nq', 'H:kilt_triviaqa', 'H:kilt_hotpotqa', 'H:kilt_popqa'], 'Re-rank': ['H:msmarco_rerank_psg'], 'ICL': ['H:icl_trec_coarse', 'H:icl_trec_fine', 'H:icl_banking77', 'H:icl_clinic150'],
       'SDQA': ['L:qasper'], 'Few-shot': ['L:trec', 'L:triviaqa', 'L:samsum'], 'Summ': ['L:qmsum', 'L:multi_news'], 'Code': ['L:lcc', 'L:repobench-p']}
TASKS = [t for ts in FAM.values() for t in ts]
def path(D, i, t, hy):
    if t[0] == 'L': return f'{D}/m_lb16k_a100/longbench_{i}/pred/{t[2:]}.jsonl'
    return f'{D}/{"m_helmet200r_a100" if hy and "trec" not in t else "m_helmet200_a100"}/helmet_{i}_len16384/{t[2:]}.jsonl'
def otype(s):
    s = s.strip(); w = s.split()
    if not s: return 'empty'
    if len(w) >= 12 and len(set(zip(w, w[1:], w[2:]))) < 0.5 * (len(w) - 2): return 'repeat'
    if re.search(r'\[answer\]', s): return 'placeholder'
    return 'other'
def load(D, i, hy=False):
    o = {}
    for t in TASKS:
        f = path(D, i, t, hy)
        if not os.path.exists(f): return None
        o[t] = {}
        for x in map(json.loads, open(f)):
            if 'score' not in x: continue
            k = x['input_sha256']; v = (100 * float(x['score']), x.get('generated_tokens', 0), str(x.get('output', x.get('pred', ''))))
            assert k not in o[t] or abs(o[t][k][0] - v[0]) < 1e-9, f'inconsistent duplicate {D} {i} {t}'
            o[t][k] = v
    return o
for b, kb, h, B in (('3', '7', '1', '5.155'), ('6', '13', '5', '5.762')):
    Y = {'s0le': load(S0, b), 'knap': load(KN, kb), 'hyb': load(HY, h, True)}
    if any(v is None for v in Y.values()): print(B, 'missing', [k for k, v in Y.items() if v is None]); continue
    ks = {t: sorted(set.intersection(*[set(Y[c][t]) for c in Y])) for t in TASKS}
    miss = {t: [len(Y[c][t]) - len(ks[t]) for c in Y] for t in TASKS if any(len(Y[c][t]) != len(ks[t]) for c in Y)}
    M = {c: {t: np.array([Y[c][t][k][0] for k in ks[t]]) for t in TASKS} for c in Y}
    def fam(c, ix=None, drop=()):
        return np.array([np.mean([(M[c][t] if ix is None else M[c][t][ix[t]]).mean() for t in ts]) for f, ts in FAM.items() if f not in drop])
    idx = [{t: rng.integers(0, len(ks[t]), len(ks[t])) for t in TASKS} for _ in range(NB)]
    print(f'== {B}: items per task (common) ' + ' '.join(f'{t[2:]}:{len(ks[t])}' for t in TASKS) + (f' | dropped (s0le,knap,hyb) {miss}' if miss else ''))
    for a, c in (('s0le', 'hyb'), ('knap', 'hyb'), ('s0le', 'knap')):
        for drop, nm in (((), 'macro'), (('ICL',), 'macro w/o ICL (diag)')):
            d = (fam(c, drop=drop) - fam(a, drop=drop)); bs = np.array([(fam(c, ix, drop) - fam(a, ix, drop)).mean() for ix in idx]); lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f'  {c} - {a} {nm}: {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]' + (' | ' + ' '.join(f'{f} {x:+.1f}' for f, x in zip(FAM, d)) if not drop else ''))
    for f, ts in FAM.items():
        dt = np.mean([Y['hyb'][t][k][1] - Y['s0le'][t][k][1] for t in ts for k in ks[t]])
        win = {}; los = {}
        for t in ts:
            for k in ks[t]:
                a, c = Y['s0le'][t][k], Y['hyb'][t][k]
                if c[0] > a[0] + 50: win[otype(a[2])] = win.get(otype(a[2]), 0) + 1
                if a[0] > c[0] + 50: los[otype(c[2])] = los.get(otype(c[2]), 0) + 1
        print(f'    {f:8s} hybrid-only right {sum(win.values())} (s0le outputs {win}), s0le-only right {sum(los.values())} (hybrid outputs {los}); mean dtok hyb-s0le {dt:+.1f}')
