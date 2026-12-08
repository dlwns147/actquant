# 11-29 MAD-AL ROUND-1 READ (registered 11-29 03:5x, PROJECT.md): does a per-model learned objective M, trained with the designed MAD pairs,
# order held-out MAD pairs better than J? M = ridge on pair differences of standardised features (ln J, reverse KL, entropy gap from J's
# pass; part composition + per-depth-third attention / MLP / KV bits), label = d calibration macro (RULER 4 families + LBE 4 tasks, 16K seed 0).
# Arms: M_pool (trained on the 255 random equal-memory pool pairs only = the earlier failed design), M_mad (pool + MAD train half), J.
# 200 random half splits of the MAD pairs; sign accuracy on the test half (all pairs and the significant ones). Efficiency: |d macro| of MAD
# pairs vs random pool pairs and vs J-tied pool pairs. Falsifier (registered): M_mad must beat J on the test halves with binomial p < 0.05.
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from scipy.stats import binomtest
fd = open('tests/analysis/family_dro.py').read(); exec(fd[:fd.index("FN = ['R_niah'")])
PM = np.array([r[0] for r in rows]); PY = np.array([np.mean(r[1]) for r in rows]); PX = np.array([r[2] for r in rows])
pp = np.array([(a, b) for a in range(len(rows)) for b in range(a + 1, len(rows)) if abs(PM[a] - PM[b]) / PM[a] < 0.01]); pdX = PX[pp[:, 0]] - PX[pp[:, 1]]; pdY = PY[pp[:, 0]] - PY[pp[:, 1]]
mr = open('tests/analysis/mad_read.py').read(); exec(mr[mr.index("FAM = [["):mr.index("X = {}")])
D = f'save/awq_table/2611282040_{m}_{T}_mad'; A = {r['idx']: r for r in csv.DictReader(open(D + '/archs.csv'))}; DS = json.load(open(D + '/design.json'))
SG = {str(x['idx']): x for x in map(json.loads, open(f'save/multimetric/{m}_sgapcand.jsonl'))}
MX, MY = {}, {}
for i, r in A.items():
    it = items(int(i))
    if it is None: continue
    MY[i] = float(fams(*it).mean()); g_ = SG[r['src_idx']]['src']['chat:gov_report']; MX[i] = [float(np.log(np.mean(g_['jsd']))), float(np.log(np.mean(g_['kl_qp']))), float(np.mean(g_['dH']))] + comp(json.loads(r['arch_json']), cfg)   # = feats()['_X'] (ln J, ln reverse KL, entropy gap) from the gov-only rows
P = [(str(e['hi']), str(e['lo']), e['direction']) for e in DS if str(e['hi']) in MY and str(e['lo']) in MY]
print(f'== {m}: pool {len(rows)} configs / {len(pp)} equal-memory pairs; MAD pairs complete {len(P)} / {len(DS)}')
if len(P) < 4: sys.exit('too few MAD pairs for the split test')
mdX = np.array([np.array(MX[h]) - np.array(MX[l]) for h, l, _ in P]); mdY = np.array([MY[h] - MY[l] for h, l, _ in P])
jt = np.abs(pdX[:, 0]) <= np.log(1.05) if True else None   # feature 0 = ln J (feats '_X' order: J, reverse KL, entropy gap)
print(f'  |d macro|: MAD pairs mean {np.abs(mdY).mean():.2f} (median {np.median(np.abs(mdY)):.2f}) | random pool pairs {np.abs(pdY).mean():.2f} | J-tied pool pairs {np.abs(pdY[jt]).mean():.2f} ({jt.sum()})')
sd = np.concatenate([pdX, mdX]).std(0) + 1e-9
def fit(Z, y, lam):
    return np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ y)
def cvlam(Z, y, rng):
    idx = rng.permutation(len(y)); F = np.array_split(idx, 5); best = None
    for lam in np.logspace(-2, 4, 13):
        e = sum(((Z[f] @ fit(Z[np.setdiff1d(idx, f)], y[np.setdiff1d(idx, f)], lam) - y[f]) ** 2).sum() for f in F); best = (e, lam) if best is None or e < best[0] else best
    return best[1]
rng = np.random.default_rng(0); Zp = pdX / sd; Zm = mdX / sd; wp = fit(Zp, pdY, cvlam(Zp, pdY, rng))
acc = {'J': [0, 0], 'M_pool': [0, 0], 'M_mad': [0, 0]}
for s in range(200):
    pr = rng.permutation(len(P)); tr, te = pr[:len(P) // 2], pr[len(P) // 2:]
    Z = np.concatenate([Zp, Zm[tr]]); y = np.concatenate([pdY, mdY[tr]]); w = np.ones(len(y)); w[len(pdY):] = len(pdY) / max(len(tr), 1)   # MAD half weighted equal to the pool
    lam = cvlam(Z * np.sqrt(w)[:, None], y * np.sqrt(w), rng); wm = fit(Z * np.sqrt(w)[:, None], y * np.sqrt(w), lam)
    for nm, pred in (('J', -mdX[te, 0]), ('M_pool', Zm[te] @ wp), ('M_mad', Zm[te] @ wm)):
        ok = np.sign(pred) == np.sign(mdY[te]); acc[nm][0] += ok.sum(); acc[nm][1] += len(te)
for nm, (k, n) in acc.items():
    k1, n1 = round(k / 200), round(n / 200); print(f'  {nm:7s} test-half sign accuracy {k / n:.3f} (per split {k1} / {n1}; binomial vs 0.5 p {binomtest(k1, n1).pvalue:.3f})')
print('  per pair (direction, d macro, J says, M_pool says):', ' | '.join(f'{d} {y:+.2f} {np.sign(-x[0]):+.0f} {np.sign(z @ wp):+.0f}' for (h, l, d), y, x, z in zip(P, mdY, mdX, Zm)))
