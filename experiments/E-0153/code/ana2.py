"""E-0153 p1 step 4-5 (cont.): same-subset comparison, plan-cluster bootstrap, by budget, free signals. Reads results/p1_scores.json, p1_pairs.json."""
import json, numpy as np, collections
from scipy.stats import beta, binomtest, spearmanr
S = json.load(open('results/p1_scores.json')); pl = S['plans']; R = json.load(open('results/p1_pairs.json'))
EQ8, EQ8o = 'Eq8-2K', 'Eq8-other-corpus'
F = {'Eq8_2K': ('eq8_2k', -1), 'Eq8_worst_head': ('eq8_worst', -1), 'n_2bit_heads': ('n2bit', -1), 'logmem_mean_width': ('logmem_width', +1)}
def okv(r, name):
    k, s = F[name]; ds = (pl[r['A']][k] - pl[r['B']][k]) * s
    return None if ds == 0 else (ds > 0) == (r['d_re'] > 0)
def cp(k, n):
    return (0.0 if k == 0 else beta.ppf(.025, k, n - k + 1), 1.0 if k == n else beta.ppf(.975, k + 1, n - k))
subs = {
 'all decisive': lambda r: True,
 'no Eq8-2K-built plan in pair': lambda r: r['la'] != EQ8 and r['lb'] != EQ8,
 'no Eq8-family plan (2K or other corpus)': lambda r: r['la'] not in (EQ8, EQ8o) and r['lb'] not in (EQ8, EQ8o),
 'no JSD-built plan (JSD or mixed)': lambda r: r['la'] not in ('JSD', 'JSD+Eq8-mixed') and r['lb'] not in ('JSD', 'JSD+Eq8-mixed'),
 'neither Eq8- nor JSD-built': lambda r: r['la'] not in (EQ8, EQ8o, 'JSD', 'JSD+Eq8-mixed') and r['lb'] not in (EQ8, EQ8o, 'JSD', 'JSD+Eq8-mixed'),
}
rng = np.random.default_rng(0)
for zc in ('z', 'zadj'):
    dec_all = [r for r in R if abs(r[zc]) > 2]
    print(f'##### decisive rule: |{zc}|>2 : {len(dec_all)} of {len(R)} pairs; plans involved {len(set([r["A"] for r in dec_all]+[r["B"] for r in dec_all]))}')
    for sn, sf in subs.items():
        D = [r for r in dec_all if sf(r)]
        pls = sorted(set([r['A'] for r in D] + [r['B'] for r in D]))
        print(f'  [{sn}] pairs {len(D)} plans {len(pls)}')
        for nm in F:
            o = [okv(r, nm) for r in D]; k = sum(1 for x in o if x is True); n = sum(1 for x in o if x is not None)
            lo, hi = cp(k, n) if n else (np.nan, np.nan)
            # plan-cluster bootstrap
            bs = []
            for _ in range(1000):
                m = collections.Counter(rng.choice(pls, len(pls)))
                w = np.array([m[r['A']] * m[r['B']] for r in D], float); v = np.array([(x is True) for x in o], float); a = np.array([x is not None for x in o], float)
                if (w * a).sum() > 0: bs.append((w * v).sum() / (w * a).sum())
            pb = (np.percentile(bs,2.5), np.percentile(bs,97.5)) if len(bs) > 20 else (np.nan, np.nan)
            print(f'     {nm:18s} {k}/{n} = {k/max(n,1):.3f} exact95 [{lo:.3f},{hi:.3f}]  plan-bootstrap95 [{pb[0]:.3f},{pb[1]:.3f}]')
        # Eq8 vs logmem discordant
        a = [okv(r, 'Eq8_2K') for r in D]; b = [okv(r, 'logmem_mean_width') for r in D]
        n10 = sum(1 for x, y in zip(a, b) if x is True and y is False); n01 = sum(1 for x, y in zip(a, b) if x is False and y is True)
        if n10 + n01: print(f'     Eq8 right & logmem wrong {n10}; logmem right & Eq8 wrong {n01}; exact McNemar p={binomtest(n10, n10+n01, .5).pvalue:.3g} (pairs share plans: p optimistic)')
D = [r for r in R if abs(r['z']) > 2]
print('##### by budget (decisive |z|>2), Eq8_2K / logmem / n2bit right/n')
byb = collections.defaultdict(list)
for r in D: byb[round(min(pl[r['A']]['bytes'], pl[r['B']]['bytes']) / 1e6)].append(r)
for b, rs in sorted(byb.items()):
    print(f'  ~{b} MB pairs {len(rs)}: ' + '; '.join(f'{nm} {sum(1 for r in rs if okv(r,nm) is True)}/{sum(1 for r in rs if okv(r,nm) is not None)}' for nm in ('Eq8_2K', 'logmem_mean_width', 'n_2bit_heads')))
print('##### free signals on decisive pairs (|z|>2): agree = signal favours the plan with higher accuracy (lower cap-hit, lower rep64, shorter mean length)')
for nm, key, i in (('cap-hit rate', 'cap', 0), ('64-gram repetition rate', 'rep', 0), ('mean length', 'ng', 0)):
    ag = 0; n = 0; xs = []; ys = []
    for r in D:
        va, vb = r[key][0], r[key][1]
        if va == vb: continue
        n += 1; ag += ((va < vb) == (r['d_re'] > 0)); xs.append(-(va - vb)); ys.append(r['d_re'])
    lo, hi = cp(ag, n)
    print(f'  {nm}: agrees {ag}/{n} = {ag/n:.3f} [{lo:.3f},{hi:.3f}]  spearman(-delta, acc diff) {spearmanr(xs, ys)[0]:.3f}')
# dependence of the signal on nearly-tied-ness
print('##### ties (|z|<=2):', sum(1 for r in R if abs(r['z']) <= 2), 'pairs; Eq8 sign on them', sum(1 for r in R if abs(r['z']) <= 2 and okv(r, 'Eq8_2K') is True), '/', sum(1 for r in R if abs(r['z']) <= 2 and okv(r, 'Eq8_2K') is not None))
