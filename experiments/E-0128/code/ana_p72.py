"""p72 analysis (login node, numpy). usage: ana_p72.py <dir with cells_<set>/ npz> <set> [<set>...]  -> JSON + printed tables.
Per plan: token-weighted mean JSD vs the fp32-state reference (teacher forced on reference generations), by position bin, top-1 flip rate,
paired row-bootstrap of H7 - DB7 etc."""
import sys, json, numpy as np
d = sys.argv[1]; sets = sys.argv[2:]; PL = ['H7', 'DB7', 'HG7', 'H9', 'DB9']; BINS = [(0, 512), (512, 2048), (2048, 8192), (8192, 16384)]
def load(tag):
    J, T1, B = [], [], []
    for s in sets:
        z = np.load(f'{d}/cells_{s}/PLAN_{tag}_m1000_s16.npz'); L = z['lens']
        for i in range(len(L)): J.append(z['jsd'][i, :L[i]].astype(np.float64)); T1.append(z['top1'][i, :L[i]].astype(np.float64))
    return J, T1
D = {t: load(t) for t in PL}; n = len(D['H7'][0]); rng = np.random.default_rng(0); out = {}
def stat(J, lo, hi): # per-row (sum, count) in bin
    s = np.array([x[lo:hi].sum() for x in J]); c = np.array([len(x[lo:hi]) for x in J]); return s, c
for t in PL:
    J, T1 = D[t]; r = {}
    for nm, (lo, hi) in [('all', (0, 10 ** 9))] + [(f'{a}-{b}', (a, b)) for a, b in BINS]:
        s, c = stat(J, lo, hi); f, _ = stat(T1, lo, hi)
        r[nm] = dict(jsd=float(s.sum() / c.sum()), flip=float(1 - f.sum() / c.sum()), ntok=int(c.sum()), nrows=int((c > 0).sum()))
    out[t] = r
def boot(a, b, lo, hi, B=2000):
    sa, ca = stat(D[a][0], lo, hi); sb, cb = stat(D[b][0], lo, hi); idx = rng.integers(0, n, (B, n))
    m = lambda s, c: s[idx].sum(1) / c[idx].sum(1); df = m(sa, ca) - m(sb, cb)
    return float(df.mean()), float(np.percentile(df, 2.5)), float(np.percentile(df, 97.5))
pairs = [('H7', 'DB7'), ('HG7', 'DB7'), ('H7', 'HG7'), ('H9', 'DB9')]; out['pairs'] = {}
for a, b in pairs:
    out['pairs'][f'{a}-{b}'] = {nm: boot(a, b, lo, hi) for nm, (lo, hi) in [('all', (0, 10 ** 9))] + [(f'{x}-{y}', (x, y)) for x, y in BINS]}
# JSD vs position curve (log-spaced bins), per plan
edges = [0, 128, 256, 512, 1024, 2048, 4096, 8192, 12288, 16384]; out['curve'] = {}
for t in PL:
    J = D[t][0]; out['curve'][t] = [float(sum(x[a:b].sum() for x in J) / max(1, sum(len(x[a:b]) for x in J))) for a, b in zip(edges[:-1], edges[1:])]
out['edges'] = edges; out['n_rows'] = n
json.dump(out, open(f'{d}/ana_p72_{"_".join(sets)}.json', 'w'), indent=1)
print('rows', n)
for nm in ['all'] + [f'{a}-{b}' for a, b in BINS]:
    print(nm.ljust(10), '  '.join(f'{t}: {out[t][nm]["jsd"]*1e3:7.3f}e-3 flip {out[t][nm]["flip"]*100:5.2f}%' for t in PL), ' ntok', out['H7'][nm]['ntok'])
for k, v in out['pairs'].items(): print(k, {nm: tuple(round(x * 1e3, 3) for x in w) for nm, w in v.items()})
print('curve edges', edges)
for t in PL: print(t, [round(x * 1e3, 2) for x in out['curve'][t]])
