"""E-0128 p31 step 2 analysis (P1). cwd E-0128."""
import sys, numpy as np
sys.argv = ['mkjoint24', 'results/p24/costs24w16.npz', 'results/p29_scratch']
sys.path.insert(0, 'code'); import mkjoint24 as M
from scipy.stats import spearmanr, rankdata
d = np.load('results/probes/p31/phi.npz'); PHI = d['phi'].reshape(768, 4); MU = d['mu'].reshape(768, 4); WID = [2, 4, 6, 8]
gid = np.zeros(768, int)
for j in range(24):
    for g in range(4): gid[j * 32 + M.rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
cs = np.load('results/calib118_cost.npz')['cost'] * 4.6e-4; gc = np.zeros((96, 6))
for h in range(768): gc[gid[h]] += cs[h]
SW, stc = M.SW, M.stc
gphi = np.array([PHI[gid == g].mean(0) for g in range(96)])
rng = np.random.default_rng(0)
def sps(x, y, n=2000):
    r = spearmanr(x, y).correlation; N = len(x); bs = [spearmanr(x[i], y[i]).correlation for i in (rng.integers(0, N, N) for _ in range(n))]
    return r, np.nanstd(bs)
out = []; o = lambda s='': (print(s), out.append(s))
o(f'n heads 768, 16 calib seqs x 2048 tokens. phi = mean_t fraction of entries with |S_t-S_(t-1)| < Delta_b/2 (Delta: GGA dual-axis step, uniform width, fit on final state; b=2: level spacing 2rc).')
o('phi over heads: mean / 10-50-90 pct per width ' + '; '.join(f'b{b}: {PHI[:,i].mean():.3f} / {np.percentile(PHI[:,i],10):.2f}-{np.percentile(PHI[:,i],50):.2f}-{np.percentile(PHI[:,i],90):.2f}' for i, b in enumerate(WID)))
o('fraction of heads with phi > 0.05: ' + ', '.join(f'b{b}: {(PHI[:,i]>.05).mean():.2f}' for i, b in enumerate(WID)))
o('\n## Spearman(phi_group(b), gradient-rank - JSD-rank of group cost at b), 96 groups, bootstrap SE')
o('| b | rho (all 96) | SE | rho (24 DW82/DG82-differing groups) | SE |'); o('|---|---|---|---|---|')
def gw(bits): return np.array([bits[j * 32 + M.rank[j, g * 8]] for j in range(24) for g in range(4)])
diff = gw(np.load('results/p26b/bits_DW82.npy')) != gw(np.load('results/p27plans/bits_DG82.npy'))
for i, b in enumerate(WID):
    k = SW.index(b); dr = rankdata(gc[:, k]) - rankdata(stc[:, k])
    r1, s1 = sps(gphi[:, i], dr); r2, s2 = sps(gphi[diff, i], dr[diff]); o(f'| {b} | {r1:+.2f} | {s1:.2f} | {r2:+.2f} | {s2:.2f} |')
hd = np.isin(gid, np.where(diff)[0])
o(f'\n## phi: heads in the {diff.sum()} differing groups ({hd.sum()} heads) vs the rest ({(~hd).sum()})')
o('| b | differing | rest | diff-rest (group-level bootstrap SE) |'); o('|---|---|---|---|')
for i, b in enumerate(WID):
    a, c = gphi[diff, i], gphi[~diff, i]; se = np.sqrt(a.var(ddof=1) / len(a) + c.var(ddof=1) / len(c)); o(f'| {b} | {a.mean():.3f} | {c.mean():.3f} | {a.mean()-c.mean():+.3f} ± {se:.3f} |')
o('\n## plan-level phi: sum over heads of phi_h(b_h) (heads at b>=16: 0) ; mean per head; erased write energy mu (unweighted, sum over heads) ; state MB from p26/p27/p28 ledgers where known')
plans = {'P82_K3u2 (cliff, 6.8MB)': 'p26plans/bits_P82_K3u2.npy', 'P93_K3u12 (cliff, 6.3MB)': 'p26plans/bits_P93_K3u12.npy', 'GJ82 (collapse)': 'p28plans/bits_GJ82.npy', 'GJ72 (collapse)': 'p28plans/bits_GJ72.npy', 'GJ93 (collapse)': 'p28plans/bits_GJ93.npy',
         'P82_K3u0 (9.1MB ok)': 'p26plans/bits_P82_K3u0.npy', 'P93_K3u8 (10.9MB ok)': 'p26plans/bits_P93_K3u8.npy', 'P82_K2u8 (18MB ok)': 'p26plans/bits_P82_K2u8.npy',
         'DG82': 'p27plans/bits_DG82.npy', 'DW82': 'p26b/bits_DW82.npy', 'JG72': 'p27plans/bits_JG72.npy'}
o('| plan | sum phi | mean phi | sum mu | mean width | heads at 2 / 4 / 6 / 8 / >=16 |'); o('|---|---|---|---|---|---|')
for n, f in plans.items():
    try: b = np.load('results/' + f)
    except Exception as e: o(f'| {n} | missing |'); continue
    s = m = 0; ms = 0
    for i, w in enumerate(WID): s += PHI[b == w, i].sum(); ms += MU[b == w, i].sum()
    o(f'| {n} | {s:.1f} | {s/768:.3f} | {ms:.3f} | {b.mean():.2f} | ' + ' / '.join(str(int((b == w).sum())) for w in WID) + f' / {int((b>=16).sum())} |')
open('results/probes/p31/step2.md', 'w').write('\n'.join(out))
