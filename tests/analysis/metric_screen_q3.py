# 11-25 METRIC SCREEN, QWEN3 (registered in PROJECT.md before the run; zero GPU). Metric variants from the stored per-token statistics
# (gov_tok_pp512_s128_chat, 4096 tokens, the stage-2 window) of the RULER testbed: does any reading order equal-memory configs by RULER
# 16K better than J, or add information to J + memory? No constants are tuned. Usage: KNAP=0|1 python3 tests/analysis/metric_screen_q3.py
import os, sys, csv, json, numpy as np
sys.path.insert(0, '.')
from scipy.stats import spearmanr, norm
import types; _stub = 'torch' not in sys.modules; sys.modules.setdefault('torch', types.ModuleType('torch'))
from utils.func import get_net_info
if _stub: sys.modules.pop('torch')                            # scipy must not see the stub
m = 'Qwen3-8B'; T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; KNAP = os.environ.get('KNAP', '0') == '1'
F = ('jsd', 'kl_pq', 'ce_q', 'ce_p', 'p_top1', 'p_margin', 'p_entropy', 'q_margin_on_p', 'flip', 'tv_top5')
FAM = [[f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')], ['ruler_vt'], ['ruler_cwe', 'ruler_fwe'], ['ruler_qa_squad', 'ruler_qa_hotpot']]
cfg = json.load(open('config/qwen3.json'))[m]
mem = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
def readings(X):
    c = {k: X[:, j].astype(float) for j, k in enumerate(F)}; j = np.clip(c['jsd'], 0, None); d = c['q_margin_on_p'] - c['p_margin']
    return {'J (mean JSD)': j.mean(), 'KL(p||q)': c['kl_pq'].mean(), 'TV top-5': c['tv_top5'].mean(), 'excess CE': (c['ce_q'] - c['ce_p']).mean(),
            'JS distance (p=1/2)': np.sqrt(j).mean(), 'JSD power 2 (tail)': np.sqrt((j ** 2).mean()), 'flip rate': c['flip'].mean(),
            'Bayes risk R': (c['flip'] * c['p_top1'] * (1 - np.exp(-c['p_margin']))).mean(),
            'margin crossing C': norm.cdf(-(c['p_margin'] + d.mean()) / d.std()).mean(), 'margin noise s': d.std(), 'margin shift -mu': -d.mean()}
rows, seen = [], set()
for D in (f'save/awq_table/2611241930_{m}_{T}_nvbed', f'save/awq_table/2611250100_{m}_{T}_dopt', f'save/awq_table/2611250200_{m}_{T}_selm_prbf'):
    for r in csv.DictReader(open(D + '/archs.csv')):
        B = f'{D}/m_ruler16k_pro'; z = f'{B}/token_stats/gov_tok_pp512_s128_chat/{r["idx"]}.npz'; fe = f'{B}/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl'
        a = json.loads(r['arch_json']); k = json.dumps(a, sort_keys=True); kn = (r.get('who') or '').startswith(('knap', 'grid'))
        if k in seen or (kn and not KNAP) or not (os.path.exists(z) and os.path.exists(fe)): continue
        S = {}
        for x in map(json.loads, open(fe)): S.setdefault(x['task'], []).append(float(x['score']))
        if not all(t in S for ts in FAM for t in ts): continue
        q = np.load(z); assert tuple(q['fields']) == F; seen.add(k)
        rows.append((mem(a), 100 * np.mean([np.mean([np.mean(S[t]) for t in ts]) for ts in FAM]), readings(q['stats'])))
M = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows]); names = list(rows[0][2])
if y.max() > 1000: y = y / 100
V = np.array([[r[2][k] for k in names] for r in rows]); n = len(y)
P = [(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01 and abs(y[a] - y[b]) > 2]
A_, B_ = np.array(P).T; dy = np.sign(y[A_] - y[B_])
ok = np.array([(np.sign(V[B_, k] - V[A_, k]) == dy) for k in range(len(names))]).astype(float)
print(f'== KNAP={int(KNAP)}: {n} configs, {len(P)} same-memory pairs, RULER {y.min():.1f}-{y.max():.1f}, memory {M.min():.2f}-{M.max():.2f}')
rg = np.random.default_rng(0); bs = []
for _ in range(4000):
    w = np.bincount(rg.integers(n, size=n), minlength=n); pw = w[A_] * w[B_]
    if pw.sum(): bs.append((ok * pw).sum(1) / pw.sum())
bs = np.array(bs); Z = np.column_stack([np.ones(n), M - M.mean(), (M - M.mean()) ** 2])
g = lambda v: np.log(v) if (v > 0).all() else v
res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
def cv(cols):
    e = np.zeros(n); fold = np.random.default_rng(1).permutation(n) % 10; Xc = np.column_stack([Z] + cols)
    for f in range(10):
        tr = fold != f; b = np.linalg.lstsq(Xc[tr], y[tr], rcond=None)[0]; e[~tr] = y[~tr] - Xc[~tr] @ b
    return np.sqrt((e ** 2).mean())
lj = g(V[:, 0]); base = cv([lj]); ry = res(y); K = len(names) - 1
print(f'   CV RMSE: memory only {cv([]):.2f}, + ln J {base:.2f}   ({K} alternatives; CI level {100 * (1 - .05 / K):.1f} % = Bonferroni)')
for k, nm in enumerate(names):
    d = bs[:, k] - bs[:, 0]; lo, hi = np.percentile(d, [2.5 / K, 100 - 2.5 / K]) if k else (0, 0)
    print(f'  {nm:20s} pair order {ok[k].mean():.3f} | minus J {ok[k].mean() - ok[0].mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | partial rho with RULER {spearmanr(res(g(V[:, k])), ry)[0]:+.3f}'
          f' | corr with J beyond memory {np.corrcoef(res(g(V[:, k])), res(lj))[0, 1]:+.3f} | CV RMSE alone {cv([g(V[:, k])]):.2f}, with J {cv([lj, g(V[:, k])]) if k else base:.2f}')
