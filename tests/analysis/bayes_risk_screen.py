# 11-24 metric screen (zero GPU): decision-theoretic reading R = E_t[p_FP(a_FP) - p_FP(a_Q)] = expected greedy-token accuracy loss
# under the teacher as posterior (exact if FP16 is calibrated). From stored token_stats (gov_tok_pp128_s32_chat_n32): a flip is
# approximated as a swap to the teacher's top-2 (65 % of flips per finding 31b), p_FP(top2) = p_top1 * exp(-p_margin).
# Compared with J (mean per-token JSD, same tokens) and the raw flip rate on the Llama rotpool (94 configs, RULER 16K, non-verdict):
# same-budget pair order (|memory diff| < 1 %, RULER macro gap > 2) and Spearman of the memory-adjusted residuals.
import json, csv, glob, numpy as np
from scipy.stats import spearmanr
R_ = 'save/awq_table/2609281800_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_rotpool'
F = ('jsd', 'kl_pq', 'ce_q', 'ce_p', 'p_top1', 'p_margin', 'p_entropy', 'q_margin_on_p', 'flip', 'tv_top5')
FAM = [[f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')], ['ruler_vt'], ['ruler_cwe', 'ruler_fwe'], ['ruler_qa_squad', 'ruler_qa_hotpot']]
mem = {int(r['idx']): float(r['memory_gib']) for r in csv.DictReader(open(R_ + '/archs.csv'))}
rows = []
for f in glob.glob(R_ + '/m_rot_s1/token_stats/gov_tok_pp128_s32_chat_n32/*.npz'):
    i = int(f.split('/')[-1][:-4]); z = np.load(f); X = z['stats']; assert tuple(z['fields']) == F
    c = {k: X[:, j] for j, k in enumerate(F)}
    res = json.load(open(f'{R_}/m_rot_s1/result_{i}.json')).get('ruler', {})
    if not all(t in res for ts in FAM for t in ts): continue
    y = 100 * np.mean([np.mean([float(res[t]) for t in ts]) for ts in FAM])
    risk = c['flip'] * c['p_top1'] * (1 - np.exp(-c['p_margin']))
    rows.append((i, mem[i], y, c['jsd'].mean(), c['flip'].mean(), risk.mean()))
A = np.array(rows); print(f'{len(A)} configs')
names = ['J (mean JSD)', 'flip rate', 'Bayes risk R']
for k, nm in enumerate(names):
    v = A[:, 3 + k]; ok = n = 0
    for a in range(len(A)):
        for b in range(a + 1, len(A)):
            if abs(A[a, 1] - A[b, 1]) / A[a, 1] < 0.01 and abs(A[a, 2] - A[b, 2]) > 2:
                n += 1; ok += (v[a] < v[b]) == (A[a, 2] > A[b, 2])
    Xm = np.column_stack([np.ones(len(A)), A[:, 1], A[:, 1] ** 2]); res_y = A[:, 2] - Xm @ np.linalg.lstsq(Xm, A[:, 2], rcond=None)[0]
    res_v = np.log(v + 1e-9) - Xm @ np.linalg.lstsq(Xm, np.log(v + 1e-9), rcond=None)[0]
    print(f'  {nm:14s}: same-memory pair order {ok}/{n} = {ok / max(n, 1):.3f} | Spearman(memory-adjusted log metric, RULER residual) {spearmanr(res_v, res_y)[0]:+.3f}')
