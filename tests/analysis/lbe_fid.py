# 11-26 FIDELITY ON AN ALLOWED CALIBRATION FAMILY (LongBench-E hotpotqa / 2wikimqa / passage_count / passage_retrieval_en; diagnosis):
# (1) nvcheck ours vs knapsack-FP16 at 4.548 / 5.155 / 5.357 / 5.762 (H200) vs the FP16 reference on H200: text similarity to FP16
#     per item, paired bootstrap; does the verdict's mid-budget sign (knapsack more faithful at >= 5.155) appear on this allowed task?
# (2) the 86-config A100 yardstick vs the FP16 reference on A100 (when present): fidelity as a DENSE label per config, and the
#     equal-memory agreement of J / root J with it (accuracy is a coarse, noisy label; fidelity uses every generated token).
import os, json, glob, difflib, numpy as np
B_ = 'save/awq_table'; T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; LT = ['hotpotqa', '2wikimqa', 'passage_count', 'passage_retrieval_en']
def rd(f):
    out = {}
    if os.path.exists(f):
        for l in open(f):
            try: x = json.loads(l); out[x.get('input_sha256') or x.get('_id')] = x
            except ValueError: pass
    return out
sim = lambda a, b: difflib.SequenceMatcher(None, (a or '').split()[:300], (b or '').split()[:300], autojunk=False).ratio()
def P(D, sub, i, t): return rd(f'{D}/{sub}/longbench_e_{i}/pred_e/{t}.jsonl')
FPD = f'{B_}/2611262340_Qwen3-8B_{T}_fp16ref'; NV = f'{B_}/2611241700_Qwen3-8B_{T}_nvcheck'
print('== (1) nvcheck (H200) fidelity to FP16 (H200): ours - knapsack [95 % item bootstrap] per task and pooled')
for j, b in enumerate(['4.548', '5.155', '5.357', '5.762']):
    line = f'  {b}:'; allo, allk = [], []
    for t in LT:
        F = P(FPD, 'm_lbenv_pro', 0, t); O = P(NV, 'm_lbenv_pro', 2 * j, t); K = P(NV, 'm_lbenv_pro', 2 * j + 1, t); ks = set(F) & set(O) & set(K)
        if not ks: line += f' {t} n/a |'; continue
        fo = np.array([sim(O[k]['pred'], F[k]['pred']) for k in ks]); fk = np.array([sim(K[k]['pred'], F[k]['pred']) for k in ks]); allo += list(fo); allk += list(fk)
        line += f' {t} {fo.mean() - fk.mean():+.3f} |'
    if allo:
        a_, k_ = np.array(allo), np.array(allk); rg = np.random.default_rng(0); n = len(a_)
        bs = [np.mean(a_[i] - k_[i]) for i in (rg.integers(0, n, n) for _ in range(2000))]
        line += f' pooled ours {a_.mean():.3f} knap {k_.mean():.3f} diff {a_.mean() - k_.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] (n {n})'
    print(line)
