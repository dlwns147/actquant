# 11-27 copy of lbe_read.py with the sample-surprisal gap S added (surprisal_gap.py).
# 11-26 REGISTERED SECOND YARDSTICK readout (PROJECT.md 11-26 14:5x): every stored multi-aspect reading on Qwen3 judged by
# equal-memory agreement with LongBench-E (4 non-verdict tasks, equal weight, LongBench-E length bins averaged), next to the same
# readings judged by RULER 16K on the same configs. Config bootstrap, Bonferroni over 16 readings. LBE split-half ceiling.
import os, sys, csv, json, types, hashlib, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
src = open('tests/analysis/mm_read.py').read(); exec(src[src.index('FAM = '):src.index('def qwen3')])   # FAM, load, feats (same definitions)
_f = feats
def feats(x):
    o = _f(x); s_ = x['src']['chat:gov_report']; o['surprisal gap S'] = float(np.mean(np.array(s_['kl_qp']) + np.array(s_['dH']))); return o   # 11-27 surprisal_gap.py
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; LT = ('hotpotqa', '2wikimqa', 'passage_count', 'passage_retrieval_en')
def lbe(D, i, half=None, per=False):
    o = []
    for t in LT:
        f = f'{D}/m_lbenv_pro/longbench_e_{i}/pred_e/{t}.jsonl'
        if not os.path.exists(f): return None
        R = [x for x in map(json.loads, open(f)) if 'score' in x]
        if not R: return None
        if half is not None: R = [x for x in R if int(hashlib.md5(x['input_sha256'].encode()).hexdigest(), 16) % 2 == half]
        b = {}
        for x in R: b.setdefault(0 if x['length'] < 4000 else 1 if x['length'] < 8000 else 2, []).append(100 * float(x['score']))
        o.append(np.mean([np.mean(v) for v in b.values()]))
    return o if per else float(np.mean(o))
m = 'Qwen3-8B'; cfg = json.load(open('config/qwen3.json'))[m]; S = load(m); rows, seen = [], set()
for D in (f'save/awq_table/2611241930_{m}_{T}_nvbed', f'save/awq_table/2611250100_{m}_{T}_dopt', f'save/awq_table/2611250200_{m}_{T}_selm_prbf'):
    for r in csv.DictReader(open(D + '/archs.csv')):
        fe = f'{D}/m_ruler16k_pro/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl'; a = json.loads(r['arch_json']); k = json.dumps(a, sort_keys=True); x = S.get((D, r['idx']))
        if k in seen or (r.get('who') or '').startswith(('knap', 'grid')) or x is None or not os.path.exists(fe): continue
        y2 = lbe(D, r['idx'])
        if y2 is None: continue
        R_ = {}
        for y in map(json.loads, open(fe)): R_.setdefault(y['task'], []).append(float(y['score']))
        if not all(t in R_ for ts in FAM for t in ts): continue
        seen.add(k); M = get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
        rows.append((M, 100 * np.mean([np.mean([np.mean(R_[t]) for t in ts]) for ts in FAM]), y2, feats(x), lbe(D, r['idx'], 0), lbe(D, r['idx'], 1), lbe(D, r['idx'], per=True)))
n = len(rows); print(f'== Qwen3: {n} of 86 configs have LongBench-E (RTXPro6000)')
if n < 20: sys.exit()
M = np.array([r[0] for r in rows]); YR = np.array([r[1] for r in rows]); YL = np.array([r[2] for r in rows]); H0 = np.array([r[4] for r in rows]); H1 = np.array([r[5] for r in rows])
names = [k for k in rows[0][3] if k != '_srcs']; V = {k: np.array([r[3][k] for r in rows]) for k in names}
S4 = np.array([r[3]['_srcs'] for r in rows]); Z_ = np.column_stack([np.ones(n), M, M ** 2]); res = S4 - Z_ @ np.linalg.lstsq(Z_, S4, rcond=None)[0]; z = res / res.std(0)
V['worst case of 4 sources'] = z.max(1); V['mean ln J of 4 sources'] = S4.mean(1); names += ['worst case of 4 sources', 'mean ln J of 4 sources']
P_ = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01]); A, B = P_.T
W = np.array([V[k][A] - V[k][B] for k in names])
def ag(dy, w): return np.array([-(w * dy * v).sum() / np.sqrt((w * dy ** 2).sum() * (w * v ** 2).sum()) for v in W])
h0, h1 = H0[A] - H0[B], H1[A] - H1[B]; rr = (h0 * h1).sum() / np.sqrt((h0 ** 2).sum() * (h1 ** 2).sum()); sb = 2 * rr / (1 + rr)
print(f'   {len(P_)} equal-memory pairs | LBE split-half pair reliability {rr:+.3f} -> Spearman-Brown {sb:+.3f} -> agreement ceiling {np.sqrt(max(sb, 0)):.3f}')
PT = np.array([r[6] for r in rows]); print('   per task: mean / rms equal-memory pair difference / J agreement: ' + ' | '.join(f'{t} {PT[:, j].mean():.1f} / {np.sqrt(((PT[A, j] - PT[B, j]) ** 2).mean()):.2f} / {-np.sum((PT[A, j] - PT[B, j]) * W[0]) / np.sqrt(np.sum((PT[A, j] - PT[B, j]) ** 2) * np.sum(W[0] ** 2) + 1e-12):+.2f}' for j, t in enumerate(LT)))
print(f'   RULER vs LBE pair agreement {(np.sum((YR[A]-YR[B])*(YL[A]-YL[B]))/np.sqrt(np.sum((YR[A]-YR[B])**2)*np.sum((YL[A]-YL[B])**2))):+.3f}')
rg = np.random.default_rng(0); K = len(names) - 1; q = 100 * .025 / K; out = {}
for lab, Y in (('LBE', YL), ('RULER', YR)):
    dy = Y[A] - Y[B]; c0 = ag(dy, np.ones(len(P_))); bs = []
    for _ in range(3000):
        u = np.bincount(rg.integers(n, size=n), minlength=n); w = (u[A] * u[B]).astype(float)
        if w.sum(): bs.append(ag(dy, w))
    bs = np.array(bs); print(f'-- judged by {lab} (CI level {100 - 100 * .05 / K:.2f} %)')
    for k, nm_ in enumerate(names):
        d = bs[:, k] - bs[:, 0]; lo, hi = np.percentile(d, [q, 100 - q]); out[(lab, nm_)] = (c0[k], lo, hi); print(f'  {nm_:26s} agreement {c0[k]:+.3f} | minus J {c0[k] - c0[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]')
j = out[('LBE', 'J')][0]; b = [k for k in names if k != 'J' and out[('LBE', k)][1] > 0 and out[('RULER', k)][2] > 0]
print(f'RULE: J LBE agreement {j:+.3f}; readings beating J on LBE (CI above 0) and not significantly worse on RULER: {b or "none"}')
