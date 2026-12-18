"""E-0152 p2 step 4: score Eq.8 (2K, 4K) forecasts against measured paired JSD changes. numpy only."""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from jsd152 import jsd, load
O = '/SSD/actquant_rloop/E-0152/out'; R = '/SSD/actquant_rloop/work/rloop/experiments/E-0152/results'; CA = '/SSD/actquant_rloop/E-0152/jsd'; os.makedirs(CA, exist_ok=True)
F = json.load(open(f'{R}/forecasts.json'))['exchanges']; rng = np.random.default_rng(1520)
def J(tag, w):
    f = f'{CA}/{tag}_{w}.npy'
    if os.path.exists(f): return np.load(f)
    x = jsd(*load('ref', w), *load(tag, w)); np.save(f, x); return x
NB = 14   # 1024-token blocks over tokens 2049..16384 (decode steps 0..14335)
def blocks(tag):  # [2 docs, 14 blocks]
    return np.stack([J(tag, w).reshape(NB, 1024).mean(1) for w in (0, 1)])
base = blocks('base'); X = [blocks(f'x{n:02d}') for n in range(24)]
EARLY = [0, 1, 2, 3]; LATE = list(range(8, 14))   # tokens 2049-6144 ; 10241-16384
def meas(sel):
    out = []
    for x in X:
        d = (x - base)[:, sel].ravel(); out.append((d.mean(), d.std(ddof=1) / np.sqrt(d.size)))
    return np.array(out)
def rank(v):
    o = np.argsort(v); r = np.empty(len(v)); r[o] = np.arange(len(v))
    for u in np.unique(v):
        m = v == u
        if m.sum() > 1: r[m] = r[m].mean()
    return r
def spear(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0: return np.nan
    return float(np.corrcoef(rank(a), rank(b))[0, 1])
def sboot(a, b, n=4000):
    v = [spear(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(n))]; v = [x for x in v if x == x]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
def binom_cdf(k, n, p): from math import comb; return sum(comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k + 1))
def cp(k, n):   # Clopper-Pearson 95%
    if n == 0: return (np.nan, np.nan)
    def bis(f, lo=0., hi=1.):
        for _ in range(60):
            m = (lo + hi) / 2; (lo, hi) = (m, hi) if f(m) else (lo, m)
        return lo
    L = 0. if k == 0 else bis(lambda p: 1 - binom_cdf(k - 1, n, p) < 0.025)
    U = 1. if k == n else bis(lambda p: binom_cdf(k, n, p) > 0.025)
    return float(L), float(U)
def score(sel, key, idx, name):
    M = meas(sel); pred = np.array([F[i][key] for i in idx]); m = M[idx, 0]; se = M[idx, 1]
    dec = np.abs(m) > 2 * se; ps = np.sign(pred); ok = (ps == np.sign(m)) & dec
    k, n = int(ok.sum()), int(dec.sum())
    # all-exchanges sign accuracy with ties counted apart (ties = within 2 SE)
    rb = sboot(pred, m) if len(idx) > 3 else (np.nan, np.nan)
    return dict(name=name, n_ex=len(idx), n_decisive=n, n_tie=len(idx) - n, k_correct=k, acc=(k / n if n else None), ci=cp(k, n), spearman=spear(pred, m), spearman_ci=rb)
ALL = list(range(24)); res = {}
steps = {s: [i for i in ALL if F[i]['step'] == s] for s in ('2<->3', '3<->4', '4<->6')}
for key, kn in (('pred_sign_2K', 'eq8_2K_dcost'), ('pred_sign_4K', 'eq8_4K_dcost')):
    for sn, sel in (('all', list(range(NB))), ('early', EARLY), ('late', LATE)):
        res[f'{kn}|{sn}|all'] = score(sel, kn, ALL, f'{kn} {sn} all')
        for st, ix in steps.items(): res[f'{kn}|{sn}|{st}'] = score(sel, kn, ix, f'{kn} {sn} {st}')
        for g in ('large', 'small', 'opposite'): res[f'{kn}|{sn}|grp_{g}'] = score(sel, kn, [i for i in ALL if F[i]['group'] == g], f'{kn} {sn} {g}')
        res[f'{kn}|{sn}|growth'] = score(sel, kn, [i for i in ALL if F[i]['growth_head']], f'{kn} {sn} growth-head')
tab = []
for sn, sel in (('all', list(range(NB))), ('early', EARLY), ('late', LATE)):
    M = meas(sel); tab.append(dict(split=sn, mean_dJSD=[float(x) for x in M[:, 0]], se=[float(x) for x in M[:, 1]], n_exceed_2se=int((np.abs(M[:, 0]) > 2 * M[:, 1]).sum()), n_exceed_1se=int((np.abs(M[:, 0]) > M[:, 1]).sum())))
bj = {sn: float(base[:, sel].mean()) for sn, sel in (('all', list(range(NB))), ('early', EARLY), ('late', LATE))}
# worst 5 errors (all tokens): largest |rank(pred)-rank(meas)| for 2K and 4K
worst = {}
M = meas(list(range(NB)))
for kn in ('eq8_2K_dcost', 'eq8_4K_dcost'):
    pr = np.array([F[i][kn] for i in ALL]); d = np.abs(rank(pr) - rank(M[:, 0])); o = np.argsort(-d)[:5]
    worst[kn] = [dict(id=int(i), up=F[i]['up'], down=F[i]['down'], growth=F[i]['growth_head'], pred=float(pr[i]), meas=float(M[i, 0]), se=float(M[i, 1]), rank_gap=float(d[i])) for i in o]
# growth: late-minus-early mean change, per exchange
ML, ME = meas(LATE), meas(EARLY)
json.dump(dict(scores=res, table=tab, base_mean_jsd=bj, worst=worst, late_minus_early_corr=spear(ML[:, 0], ME[:, 0])), open(f'{R}/scores.json', 'w'), indent=1)
for k, v in res.items():
    if k.endswith('|all') or k.endswith('growth'): print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a not in ('name',)})
print('base mean JSD', bj); print({t['split']: (t['n_exceed_2se'], t['n_exceed_1se']) for t in tab})
