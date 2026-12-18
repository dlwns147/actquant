"""E-0154 step 5 (login node, light numpy): score the frozen scores ONCE by E-0153 p4_rule.json. Run only after results/p1_scores_frozen.json(.sha256) exists.
 pairs = the 210 common-cell pairs of p4_rule; d_AB = accuracy difference (A-B) on the 480 common (item, seed) cells (E-0153 p4_common.item_means, as p4_ana).
 score difference for a cost: s = cost_B - cost_A (higher = A predicted more accurate); long-memory width rule: width_A - width_B.
 Spearman(s, d_AB); plan bootstrap (resample plans with replacement, pair weight = multiplicity_A x multiplicity_B, weighted Spearman) of the paired difference to Eq. 8 2K and to the strongest rival;
 leave-one-plan-out range; the 45 pairs without Eq. 8-built plans; reliability over streams (stream halves).
usage: python score154.py <frozen.json> <out.json>   (cwd = experiments/E-0153 for p4_common)"""
import json, sys, os, hashlib, itertools, collections
import numpy as np
from scipy.stats import spearmanr, rankdata
ARGV = [os.path.abspath(x) for x in sys.argv[1:3]]
sys.path.insert(0, 'code'); os.chdir('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0153')
from p4_common import build, item_means
FZ = ARGV[0]
fz_raw = open(FZ, 'rb').read(); assert hashlib.sha256(fz_raw).hexdigest() == open(FZ + '.sha256').read().strip(), 'frozen scores changed'
F = json.loads(fz_raw); d = build(); rule = json.load(open('results/p4_rule.json'))
assert rule['sha256_of_body_without_this_field'] == F['rule_sha256']
pairs = [tuple(p) for p in rule['pairs']]; U = rule['plans']; idx = {p: i for i, p in enumerate(U)}; n = 120; NS = F['streams']
Mc = np.array([item_means(d.cells[a], d.cells[b], d.C21, d.ii) for a, b in pairs]); dc = Mc.mean(1) * 100
PA = np.array([idx[a] for a, b in pairs]); PB = np.array([idx[b] for a, b in pairs]); eq8b = np.array([d.eq8built(p) for p in U])
noeq = np.array([i for i, (a, b) in enumerate(pairs) if not (d.eq8built(a) or d.eq8built(b))])


def cost_vec(key, streams=None):
    """per-plan cost (mean over the chosen streams) ; sign so that LOWER = better is kept for costs, widths flipped to a cost."""
    v = np.zeros(len(U))
    for p in U:
        pl = F['plans'][p]
        if key in ('eq8_2k', 'n2bit', 'eq8_worst'): v[idx[p]] = pl[key]
        elif key == 'logmem_width': v[idx[p]] = -pl[key]
        else: v[idx[p]] = np.mean([pl['streams'][str(k)][key] for k in (streams if streams is not None else range(NS))])
    return v


SC = {'C_w (live, token-local g)': 'cw', 'C unweighted': 'cu', 'C_w full-sequence g (diagnostic)': 'cf', 'Eq. 8 2K': 'eq8_2k', 'Eq. 8 16K (these streams)': 'eq8_16k', 'long-memory width rule': 'logmem_width',
      'n 2-bit heads': 'n2bit', 'worst-head Eq. 8 2K': 'eq8_worst'}


def wrank(x, w):
    o = np.argsort(x, kind='stable'); xs, ws = x[o], w[o]; r = np.empty(len(x)); cw = np.cumsum(ws) - ws / 2
    # ties: average the weighted mid-ranks of equal values
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]: j += 1
        r[o[i:j + 1]] = cw[i:j + 1].mean(); i = j + 1
    return r


def wspear(x, y, w):
    rx, ry = wrank(x, w), wrank(y, w); mx, my = (w * rx).sum() / w.sum(), (w * ry).sum() / w.sum()
    c = (w * (rx - mx) * (ry - my)).sum(); return c / np.sqrt((w * (rx - mx) ** 2).sum() * (w * (ry - my) ** 2).sum())


def sdiff(cost):  # higher = A more accurate
    return cost[PB] - cost[PA]


out = dict(n_pairs=len(pairs), n_streams=NS, frozen_sha256=hashlib.sha256(fz_raw).hexdigest()); costs = {k: cost_vec(v) for k, v in SC.items()}
out['rho_all'] = {k: float(spearmanr(sdiff(c), dc)[0]) for k, c in costs.items()}
out['rho_noeq8_45'] = {k: float(spearmanr(sdiff(c)[noeq], dc[noeq])[0]) for k, c in costs.items()}
out['rho_per_stream'] = {k: [float(spearmanr(sdiff(cost_vec(v, [s])), dc)[0]) for s in range(NS)] for k, v in SC.items() if v in ('cw', 'cu', 'cf', 'eq8_16k')}
# leave-one-plan-out
lopo = {}
for k, c in costs.items():
    s = sdiff(c); r = []
    for p in range(len(U)):
        m = (PA != p) & (PB != p); r.append(float(spearmanr(s[m], dc[m])[0]))
    lopo[k] = [min(r), max(r)]
out['lopo_range'] = lopo
# plan bootstrap
rng = np.random.default_rng(154); B = 2000; names = list(costs); boots = {k: np.zeros(B) for k in names}
for b in range(B):
    m = rng.multinomial(len(U), [1 / len(U)] * len(U)).astype(float); w = m[PA] * m[PB]
    for k in names: boots[k][b] = wspear(sdiff(costs[k]), dc, w) if w.sum() > 0 else np.nan
out['boot_ci95'] = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in boots.items()}
riv = [k for k in names if k.startswith(('Eq. 8 2K', 'Eq. 8 16K', 'long-memory', 'C unweighted'))]; strongest = max(riv, key=lambda k: out['rho_all'][k]); out['strongest_rival'] = strongest
cwk = 'C_w (live, token-local g)'; out['paired_diff'] = {}
for r_ in ['Eq. 8 2K', strongest]:
    df = boots[cwk] - boots[r_]; out['paired_diff'][r_] = dict(point=out['rho_all'][cwk] - out['rho_all'][r_], ci95=[float(np.nanpercentile(df, 2.5)), float(np.nanpercentile(df, 97.5))], frac_gt0=float(np.nanmean(df > 0)))
df = boots[cwk] - boots['C unweighted']; out['paired_diff']['C unweighted'] = dict(point=out['rho_all'][cwk] - out['rho_all']['C unweighted'], ci95=[float(np.nanpercentile(df, 2.5)), float(np.nanpercentile(df, 97.5))], frac_gt0=float(np.nanmean(df > 0)))
# reliability over streams: half-split of streams
rel = {}
for key in (('cw', 'cu', 'cf', 'eq8_16k') if NS >= 2 else ()):
    res = []
    for h in itertools.combinations(range(NS), NS // 2):
        o = [s for s in range(NS) if s not in h]
        if h[0] != 0: continue
        a = sdiff(cost_vec(key, list(h))); b = sdiff(cost_vec(key, o)); res.append(float(spearmanr(a, b)[0]))
    rel[key] = dict(half_half_spearman=res, mean=float(np.mean(res)), spearman_brown=float(2 * np.mean(res) / (1 + np.mean(res))))
out['stream_reliability_pair_diffs'] = rel
# plan-level reliability: Spearman of per-plan cost between two streams
out['plan_level_stream_rho'] = {key: [float(spearmanr(cost_vec(key, [i]), cost_vec(key, [j]))[0]) for i, j in itertools.combinations(range(NS), 2)] for key in ('cw', 'cu', 'cf', 'eq8_16k')}
out['sign_agreement_streams'] = {key: float(np.mean([np.mean(np.sign(sdiff(cost_vec(key, [i]))) == np.sign(sdiff(cost_vec(key, [j])))) for i, j in itertools.combinations(range(NS), 2)])) for key in ('cw', 'cu', 'cf', 'eq8_16k')}
out['sign_agreement_with_accuracy'] = {k: float(np.mean(np.sign(sdiff(c)) == np.sign(dc))) for k, c in costs.items()}
json.dump(out, open(ARGV[1], 'w'), indent=1)
for k in ('rho_all', 'rho_noeq8_45', 'lopo_range', 'boot_ci95', 'paired_diff', 'strongest_rival', 'sign_agreement_with_accuracy'): print(k, json.dumps(out[k], indent=0)[:1500])
print('rho_per_stream', out['rho_per_stream']); print('reliability', {k: (v['mean'], v['spearman_brown']) for k, v in rel.items()}); print('plan_level_stream_rho', out['plan_level_stream_rho'])
