# 12-01 BAS STAGE 0 (registered PROJECT.md 12-01): does the CALIBRATION macro see the verdict's knapsack - s0le differences (Qwen3, A100, same run layout)?
# Calibration families as mad_read.py (RULER niah / vt / aggregation / qa + LBE 4 tasks by length bucket); items paired by input hash; 2000 item bootstraps.
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
m = 'Qwen3-8B'; T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rng = np.random.default_rng(0)
S0 = f'save/awq_table/2611231600_{m}_{T}_s0le'; KN = f'save/awq_table/2611101700_{m}_{T}_finals'
FAM = [[f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')], ['ruler_vt'], ['ruler_cwe', 'ruler_fwe'], ['ruler_qa_squad', 'ruler_qa_hotpot']]
LT = ('hotpotqa', '2wikimqa', 'passage_count', 'passage_retrieval_en'); FN = ['R_niah', 'R_vt', 'R_aggr', 'R_qa'] + ['L_' + t[:8] for t in LT]
def load(D, i):
    f = f'{D}/m_ruler16k_a100/ruler_{i}_len16384_s50/per_example_s0.jsonl'
    if not os.path.exists(f): return None
    R = {}
    for y in map(json.loads, open(f)): R.setdefault(y['task'], {})[y['input_sha256']] = (100 * float(y['score']), y['generated_tokens'])
    L = {}
    for t in LT:
        g = f'{D}/m_lbenv_a100/longbench_e_{i}/pred_e/{t}.jsonl'
        if not os.path.exists(g): return None
        L[t] = {x['input_sha256']: (100 * float(x['score']), x['generated_tokens']) for x in map(json.loads, open(g)) if 'score' in x}
    return {**R, **L}
def famv(D0, D1, rs=None):
    o = []
    for ts in FAM + [[t] for t in LT]:
        v = []
        for t in ts:
            ks = sorted(set(D0[t]) & set(D1[t])); idx = range(len(ks)) if rs is None else rs[t]
            v.append(np.mean([D1[t][ks[j]][0] - D0[t][ks[j]][0] for j in idx]))
        o.append(np.mean(v))
    return np.array(o)
os.environ['M'] = m; vl = open('tests/analysis/verdict_len.py').read(); g = {}
exec(vl[vl.index('import os'):vl.index('P = []')].replace("sys.modules.setdefault", "0 and sys.modules.setdefault"), g)
vm = lambda I: np.mean([np.mean([np.mean([v[0] for v in I[t].values()]) for t in ts]) for ts in g['FAM'].values()])
B = [r['budget'] for r in csv.DictReader(open(S0 + '/archs.csv'))]; AG = []
print('budget | verdict knap - s0le | calibration knap - s0le [95 % CI] | per family | dtok (knap - s0le) RULER / LBE')
for b in range(10):
    D0, D1 = load(S0, b), load(KN, 2 * b + 1)
    if D0 is None or D1 is None: print(f'  {B[b]}: missing'); continue
    ks = {t: sorted(set(D0[t]) & set(D1[t])) for t in D0}; d = famv(D0, D1)
    bs = np.array([famv(D0, D1, {t: rng.integers(0, len(ks[t]), len(ks[t])) for t in ks}).mean() for _ in range(2000)]); lo, hi = np.percentile(bs, [2.5, 97.5])
    I0, I1 = g['items'](S0, b), g['items'](KN, 2 * b + 1); v = vm(I1) - vm(I0) if I0 and I1 else np.nan
    dtR = np.mean([np.mean([D1[t][k][1] - D0[t][k][1] for k in ks[t]]) for ts in FAM for t in ts]); dtL = np.mean([np.mean([D1[t][k][1] - D0[t][k][1] for k in ks[t]]) for t in LT])
    if abs(v) > 0.5: AG.append(np.sign(v) == np.sign(d.mean()))
    print(f'  {B[b]}: {v:+.2f} | {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] | ' + ' '.join(f'{n} {x:+.1f}' for n, x in zip(FN, d)) + f' | {dtR:+.1f} / {dtL:+.1f}')
print(f'sign agreement (|verdict| > 0.5): {sum(AG)} / {len(AG)}')
