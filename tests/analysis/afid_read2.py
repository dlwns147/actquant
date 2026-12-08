# 11-27 REGISTERED ANSWER-FIDELITY METRIC TEST readout (PROJECT.md). For every Qwen3 pool config with RULER and LongBench-E (A100
# yardstick outputs): A_flip = share of LBE items whose answer differs from FP16's (SQuAD normalisation: lowercase, no punctuation /
# articles / extra spaces), A_sim = mean token-sequence similarity to FP16's answer; FP16 reference = fp16ref m_lbenv_a100 (same A100
# type). Equal-memory agreement with RULER 16K (pairs within 1 % memory, config bootstrap 2000) vs J (mm rows) on the same configs.
import os, sys, csv, json, types, re, string, difflib, hashlib, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
src = open('tests/analysis/mm_read.py').read(); exec(src[src.index('FAM = '):src.index('def qwen3')])
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; LT = ('hotpotqa', '2wikimqa', 'passage_count', 'passage_retrieval_en'); m = 'Qwen3-8B'
def norm(s):
    s = (s or '').lower(); s = ''.join(ch for ch in s if ch not in set(string.punctuation)); s = re.sub(r'\b(a|an|the)\b', ' ', s); return ' '.join(s.split())
def rd(D, sub, i, t):
    f = f'{D}/{sub}/longbench_e_{i}/pred_e/{t}.jsonl'; out = {}
    if os.path.exists(f):
        for l in open(f):
            try: x = json.loads(l); out[x['input_sha256']] = x.get('pred', '')
            except (ValueError, KeyError): pass
    return out
FP = f'save/awq_table/2611262340_{m}_{T}_fp16ref'; F = {t: rd(FP, 'm_lbenv_a100', 0, t) for t in LT}
if not all(F.values()): sys.exit('FP16 A100 reference missing')
cfg = json.load(open('config/qwen3.json'))[m]; S = load(m); rows, seen = [], set()
for D in (f'save/awq_table/2611241930_{m}_{T}_nvbed', f'save/awq_table/2611250100_{m}_{T}_dopt', f'save/awq_table/2611250200_{m}_{T}_selm_prbf'):
    for r in csv.DictReader(open(D + '/archs.csv')):
        fe = f'{D}/m_ruler16k_pro/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl'; a = json.loads(r['arch_json']); k = json.dumps(a, sort_keys=True); x = S.get((D, r['idx']))
        if k in seen or (r.get('who') or '').startswith(('knap', 'grid')) or x is None or not os.path.exists(fe): continue
        P_ = {t: rd(D, 'm_lbenv_pro', r['idx'], t) for t in LT}
        if not all(P_.values()): continue
        fl, sm = [], []
        for t in LT:
            for h in set(P_[t]) & set(F[t]):
                fl.append(norm(P_[t][h]) != norm(F[t][h])); sm.append(difflib.SequenceMatcher(None, norm(P_[t][h]).split()[:200], norm(F[t][h]).split()[:200], autojunk=False).ratio())
        R_ = {}
        for y in map(json.loads, open(fe)): R_.setdefault(y['task'], []).append(float(y['score']))
        if not all(t in R_ for ts in FAM for t in ts): continue
        seen.add(k); M = get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
        rows.append((M, 100 * np.mean([np.mean([np.mean(R_[t]) for t in ts]) for ts in FAM]), {'J': -float(np.log(np.mean(x['src']['chat:gov_report']['jsd']))), 'A_flip': -float(np.mean(fl)), 'A_sim': float(np.mean(sm))}, len(fl)))
n = len(rows); print(f'== {m}: {n} configs with RULER + LongBench-E answers + FP16 A100 reference; items per config {int(np.median([r[3] for r in rows]))}')
M = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows]); names = list(rows[0][2]); V = {k: np.array([r[2][k] for r in rows]) for k in names}
P = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01]); A, B = P.T; dy = y[A] - y[B]
W = {k: V[k][A] - V[k][B] for k in names}; ag = lambda v, w: float((w * dy * v).sum() / np.sqrt((w * dy ** 2).sum() * (w * v ** 2).sum()))
c0 = {k: ag(W[k], np.ones(len(P))) for k in names}; rg = np.random.default_rng(0); bs = {k: [] for k in names}
for _ in range(2000):
    u = np.bincount(rg.integers(n, size=n), minlength=n); w = (u[A] * u[B]).astype(float)
    if w.sum():
        for k in names: bs[k].append(ag(W[k], w) - ag(W['J'], w))
print(f'  {len(P)} equal-memory pairs; agreement with RULER: ' + ' | '.join(f'{k} {c0[k]:+.3f}' + ('' if k == 'J' else f' (minus J {c0[k] - c0["J"]:+.3f} [{np.percentile(bs[k], 2.5):+.3f}, {np.percentile(bs[k], 97.5):+.3f}])') for k in names))
print(f'  mean flip rate {-V["A_flip"].mean():.3f} (range {-V["A_flip"].max():.3f}-{-V["A_flip"].min():.3f}); corr(A_flip, J) over configs {np.corrcoef(V["A_flip"], V["J"])[0, 1]:+.2f}')
# 11-27 follow-up (zero GPU): are A_sim and J complementary? held-out 2-fold ridge on (J, A_sim) vs raw J, as stack_mf v2 (200 splits)
sm = open('tests/analysis/stack_mf.py').read(); exec(sm[sm.index('def agree'):sm.index('def crossfit')])
X = np.column_stack([V['J'], V['A_sim'], M, M ** 2]); rg2 = np.random.default_rng(1); dd = []
for t in range(200):
    u = np.bincount(rg2.integers(n, size=n) if t else np.arange(n), minlength=n); half = rg2.random(n) < 0.5
    for h in (half, ~half):
        tr = np.flatnonzero(~h & (u > 0)); te = h & (u > 0); k_ = te[A] & te[B]
        if len(tr) < 20 or k_.sum() < 10: continue
        trr = np.repeat(tr, u[tr]); b_ = fit(X[trr], y[trr], ridge_cv(X[trr], y[trr], np.logspace(-3, 3, 13), rng=rg2)); w = (u[A] * u[B])[k_].astype(float)
        dd.append(agree(dy[k_], (X[A[k_]] - X[B[k_]]) @ b_[1:], w) - agree(dy[k_], V['J'][A[k_]] - V['J'][B[k_]], w))
print(f'  J + A_sim (held-out ridge) minus J: {np.median(dd):+.3f} [{np.percentile(dd, 2.5):+.3f}, {np.percentile(dd, 97.5):+.3f}]; corr of pair differences dJ vs dA_sim {np.corrcoef(W["J"], W["A_sim"])[0, 1]:+.2f}')
print('RULE: A passes if minus-J CI is above 0 on RULER: ' + ', '.join(f'{k} {"PASS" if np.percentile(bs[k], 2.5) > 0 else "FAIL"}' for k in ('A_flip', 'A_sim')))
