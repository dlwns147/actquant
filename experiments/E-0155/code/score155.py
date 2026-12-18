"""E-0155 p1 step 6-7: score the frozen scores by the E-0153 p4 rule (same statistics as E-0154 score154.py). Run only after p1_scores_frozen.json(.sha256) exists.
usage: python score155.py <frozen.json> <out.json>"""
import json, sys, os, hashlib, itertools
import numpy as np
from scipy.stats import spearmanr
ARGV = [os.path.abspath(x) for x in sys.argv[1:3]]
sys.path.insert(0, '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0153/code'); os.chdir('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0153')
from p4_common import build, item_means
FZ = ARGV[0]; raw = open(FZ, 'rb').read(); assert hashlib.sha256(raw).hexdigest() == open(FZ + '.sha256').read().strip(), 'frozen scores changed'
F = json.loads(raw); d = build(); rule = json.load(open('results/p4_rule.json')); E154 = json.load(open('../E-0154/results/p1_scores_frozen.json')); P2 = json.load(open('../E-0154/results/p2_result.json'))
pairs = [tuple(p) for p in rule['pairs']]; U = rule['plans']; idx = {p: i for i, p in enumerate(U)}; n2p = F['name2pid']; NAME = {p: d.name[p] for p in U}
Mc = np.array([item_means(d.cells[a], d.cells[b], d.C21, d.ii) for a, b in pairs]); dc = Mc.mean(1) * 100
PA = np.array([idx[a] for a, b in pairs]); PB = np.array([idx[b] for a, b in pairs]); eq8b = np.array([d.eq8built(p) for p in U])
noeq = np.array([i for i, (a, b) in enumerate(pairs) if not (d.eq8built(a) or d.eq8built(b))]); assert len(noeq) == 45
def wrank(x, w):
    o = np.argsort(x, kind='stable'); xs, ws = x[o], w[o]; r = np.empty(len(x)); cw = np.cumsum(ws) - ws / 2; i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]: j += 1
        r[o[i:j + 1]] = cw[i:j + 1].mean(); i = j + 1
    return r
def wspear(x, y, w):
    rx, ry = wrank(x, w), wrank(y, w); mx, my = (w * rx).sum() / w.sum(), (w * ry).sum() / w.sum(); c = (w * (rx - mx) * (ry - my)).sum(); return c / np.sqrt((w * (rx - mx) ** 2).sum() * (w * (ry - my) ** 2).sum())
def vec(arm, key): return np.array([F['arms'][arm][NAME[p] if False else [k for k, v in n2p.items() if v == p][0]][key] for p in U])
def sdiff(c): return c[PB] - c[PA]
costs = {'dist K3-on (primary)': vec('k3on', 'distance'), 'NLL change K3-on (secondary)': vec('k3on', 'nll_change'), 'Eq. 8 2K': np.array([E154['plans'][p]['eq8_2k'] for p in U]),
         'C_w live (E-0154)': np.array([np.mean([E154['plans'][p]['streams'][str(k)]['cw'] for k in range(4)]) for p in U])}
if 'k3off' in F['arms']: costs['dist K3-off (diagnostic)'] = vec('k3off', 'distance'); costs['NLL change K3-off (diagnostic)'] = vec('k3off', 'nll_change')
names = list(costs); out = dict(frozen_sha256=hashlib.sha256(raw).hexdigest(), n_pairs=len(pairs))
out['rho_all'] = {k: float(spearmanr(sdiff(c), dc)[0]) for k, c in costs.items()}
out['rho_noeq8_45'] = {k: float(spearmanr(sdiff(c)[noeq], dc[noeq])[0]) for k, c in costs.items()}
tid = lambda nm: [p for p in U if NAME[p] == nm][0]
def without(set_names):
    s = {tid(x) for x in set_names}; m = np.array([not (a in s and b in s) for a, b in pairs]); return m
for lab, ss in (('without_pair_H7_HG7', ['P69H7', 'P69HG7']), ('without_3_pairs_trio_P50D7_H7_HG7', ['P50D7', 'P69H7', 'P69HG7'])):
    m = without(ss); out['rho_' + lab] = dict(n=int(m.sum()), **{k: float(spearmanr(sdiff(c)[m], dc[m])[0]) for k, c in costs.items()})
big = np.abs(dc) >= 10; out['n_big'] = int(big.sum())
out['sign_acc_big'] = {k: float(np.mean(np.sign(sdiff(c)[big]) == np.sign(dc[big]))) for k, c in costs.items()}
out['sign_acc_all'] = {k: float(np.mean(np.sign(sdiff(c)) == np.sign(dc))) for k, c in costs.items()}
# bootstrap
rng = np.random.default_rng(154); B = 2000; boots = {k: np.zeros(B) for k in names}
for b in range(B):
    m = rng.multinomial(len(U), [1 / len(U)] * len(U)).astype(float); w = m[PA] * m[PB]
    for k in names: boots[k][b] = wspear(sdiff(costs[k]), dc, w) if w.sum() > 0 else np.nan
out['boot_ci95'] = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in boots.items()}
out['paired_diff_vs_eq8_2k'] = {}
for k in names:
    if k == 'Eq. 8 2K': continue
    df = boots[k] - boots['Eq. 8 2K']; out['paired_diff_vs_eq8_2k'][k] = dict(point=out['rho_all'][k] - out['rho_all']['Eq. 8 2K'], ci95=[float(np.nanpercentile(df, 2.5)), float(np.nanpercentile(df, 97.5))], frac_gt0=float(np.nanmean(df > 0)))
# 12 misorders of E-0154 p2
mis = []
for w in P2['wrong_pairs']:
    a, b = w['A'], w['B']; ia, ib = tid(a), tid(b); j = [i for i, (x, y) in enumerate(pairs) if (x, y) == (ia, ib) or (x, y) == (ib, ia)][0]; sgn = 1 if pairs[j] == (ia, ib) else -1
    r = dict(A=a, B=b, d=w['d'])
    for k, c in costs.items(): s = sgn * sdiff(c)[j]; r[k] = dict(score_diff=float(s), right=bool(np.sign(s) == np.sign(w['d'])))
    mis.append(r)
out['misorders'] = mis; out['misorders_right_count'] = {k: int(sum(m[k]['right'] for m in mis)) for k in names}
# reliability: halves of the 24 traces (plan-level Spearman of the distance, and of pair differences vs accuracy)
def planscore(arm, key, tr): return np.array([np.mean(np.array([F['arms'][arm][[k for k, v in n2p.items() if v == p][0]][key]][0])[tr]) for p in U])
rel = {}
for arm, key, lab in (('k3on', 'dist_pt', 'dist K3-on'), ('k3on', 'nll_pt', 'NLL K3-on')):
    r2 = np.random.default_rng(7); res = []; resacc = []
    for rep in range(200):
        pm = r2.permutation(24); h1, h2 = pm[:12], pm[12:]; a, b = planscore(arm, key, h1), planscore(arm, key, h2); res.append(float(spearmanr(a, b)[0])); resacc.append((float(spearmanr(sdiff(a), dc)[0]), float(spearmanr(sdiff(b), dc)[0])))
    a, b = planscore(arm, key, np.arange(0, 24, 2)), planscore(arm, key, np.arange(1, 24, 2)); r = float(spearmanr(a, b)[0])
    rel[lab] = dict(plan_level_split_half_rho_mean_200=float(np.mean(res)), sd=float(np.std(res)), even_odd=r, spearman_brown=float(2 * np.mean(res) / (1 + np.mean(res))), rho_vs_acc_half1_half2_mean=[float(np.mean([x[0] for x in resacc])), float(np.mean([x[1] for x in resacc]))], even_odd_rho_vs_acc=[float(spearmanr(sdiff(a), dc)[0]), float(spearmanr(sdiff(b), dc)[0])])
out['reliability'] = rel
# K3-on vs K3-off
if 'k3off' in F['arms']:
    on, off = costs['dist K3-on (primary)'], costs['dist K3-off (diagnostic)']; non, noff = costs['NLL change K3-on (secondary)'], costs['NLL change K3-off (diagnostic)']
    out['on_vs_off'] = dict(plan_level_rho_dist=float(spearmanr(on, off)[0]), plan_level_rho_nll=float(spearmanr(non, noff)[0]), pair_diff_rho_dist=float(spearmanr(sdiff(on), sdiff(off))[0]), pair_sign_agree_dist=float(np.mean(np.sign(sdiff(on)) == np.sign(sdiff(off)))),
        misorders_sign_changed_dist=[f"{m['A']}/{m['B']}" for m in mis if np.sign(m['dist K3-on (primary)']['score_diff']) != np.sign(m['dist K3-off (diagnostic)']['score_diff'])], per_plan_dist_ratio_off_over_on={NAME[p]: float(off[idx[p]] / on[idx[p]]) for p in U})
# verdict by the fixed rule
def verdict(k):
    rho = out['rho_all'][k]; pd = out['paired_diff_vs_eq8_2k'][k]
    if rho >= 0.91 or pd['ci95'][0] > 0: return 'CARRIES (forced-token replay carries the missing order)'
    if rho <= 0.64: return 'CLOSED (forced-token replay scores closed as carrier of the plan order)'
    return 'UNDECIDED'
out['verdict_primary'] = verdict('dist K3-on (primary)'); out['verdict_nll_secondary'] = verdict('NLL change K3-on (secondary)')
out['plan_scores'] = {NAME[p]: {k: float(c[idx[p]]) for k, c in costs.items()} for p in U}
json.dump(out, open(ARGV[1], 'w'), indent=1)
for k in ('rho_all', 'rho_noeq8_45', 'rho_without_pair_H7_HG7', 'rho_without_3_pairs_trio_P50D7_H7_HG7', 'sign_acc_big', 'boot_ci95', 'paired_diff_vs_eq8_2k', 'misorders_right_count', 'reliability', 'on_vs_off', 'verdict_primary', 'verdict_nll_secondary'):
    if k in out: print(k, json.dumps(out[k], indent=0)[:1800])
