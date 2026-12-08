# 12-02 R9: can the current yardstick tell a better metric from J at all? Per eligible panel pair (arm vs s0le, |macro d| > 0.5, b 0/3/4/6):
# paired item-bootstrap SE of the 8-family macro difference; expected sign agreement of a PERFECT metric = mean Phi(|d| / SE)
# (plug-in, treating the observed d as the truth); and the same for all within-budget pairs.
import os, sys, json, types, itertools, numpy as np
from math import erf, sqrt
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
os.environ['M'] = 'Qwen3-8B'; vl = open('tests/analysis/verdict_len.py').read(); exec(vl[vl.index('import os'):vl.index('P = []')])
rows = json.load(open('save/rule/panel_rows.json')); rng = np.random.default_rng(0); Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
def macro_boot(Ia, Ib, B=300):
    out = np.zeros(B + 1)
    per = {}
    for f, ts in FAM.items():
        for t in ts:
            ks = sorted(set(Ia[t]) & set(Ib[t])); per[t] = np.array([Ia[t][k][0] - Ib[t][k][0] for k in ks])
    for r in range(B + 1):
        out[r] = np.mean([np.mean([(per[t] if r == 0 else per[t][rng.integers(0, len(per[t]), len(per[t]))]).mean() for t in ts]) for ts in FAM.values()])
    return out[0], out[1:].std()
tot = []; allp = []
for b in (0, 3, 4, 6):
    arms = [(S0[0], b, 's0le')] + [(d, i, nm) for d, i, nm in rows if nm != 's0le' and ((d == A['knapsack'][0] and i == 2 * b + 1) or (d != A['knapsack'][0] and i == b))]
    It = {nm: items(d, i) for d, i, nm in arms}
    for nm in It:
        if nm == 's0le': continue
        d, se = macro_boot(It[nm], It['s0le'])
        if abs(d) > 0.5: tot.append((b, nm, d, se, Phi(abs(d) / se)))
    for a1, a2 in itertools.combinations(It, 2):
        d, se = macro_boot(It[a1], It[a2], B=100); allp.append((b, abs(d), se, Phi(abs(d) / se)))
for r in tot: print(f'  b{r[0]} {r[1]:10s} d {r[2]:+.2f} SE {r[3]:.2f} |d|/SE {abs(r[2]) / r[3]:.2f} P(sign right | perfect metric) {r[4]:.2f}')
p = np.array([r[4] for r in tot]); print(f'eligible pairs {len(tot)}: perfect metric expected {p.sum():.1f} / {len(tot)} (J observed 16 / 19); SD of the count {np.sqrt((p * (1 - p)).sum()):.1f}')
for b in (0, 3, 4, 6):
    q = np.array([r[3] for r in allp if r[0] == b]); z = np.array([r[1] / r[2] for r in allp if r[0] == b])
    print(f'all pairs b{b}: n {len(q)}, median |d|/SE {np.median(z):.2f}, share |d| > 2 SE {np.mean(z > 2):.2f}, perfect-metric expected concordance {q.mean():.2f}')
