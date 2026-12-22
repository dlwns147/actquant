"""late190w.py: partner p8's test (CPU, login, seconds). Do marginal bit values decided on the short records survive late in the long ones? Reads out/w, out/wl, rec190n residual norms (files present)."""
import numpy as np, glob, sys, os
sys.path.insert(0, 'experiments/E-0190/code'); import gate190w as GW
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0190/'; X = 'experiments/'; W = [2, 3, 4, 6, 8]; ix = lambda b: np.array([W.index(int(x)) for x in b])
S = [dict(np.load(f)) for f in sorted(glob.glob(D + 'out/w/*.npz'))]; L = [dict(np.load(f)) for f in sorted(glob.glob(D + 'out/wl/*.npz'))]; ot = lambda z: 1 - 'AB'.index(str(z['own']))
nz = [np.load(f) for f in glob.glob(D + 'out/rec190n/*.resid.npz')]; h2 = np.concatenate([z['h2'] for z in nz]).mean(0); print('residual norm histories', sum(len(z['rids']) for z in nz))
cs = sum(z['Oc'][:, ot(z), :, 0] for z in S); lam = np.repeat(1 / h2, 32)[:, None]
# (1) layer 0 head 16
G = lambda z, b: z['G'][:, ot(z), :, :, b]
db = np.load(X + 'E-0189/code/bits_DB7.npy').astype(int).ravel()
for nm, ZZ, b in (('short', S, 0), ('long first 1024', L, 0), ('long after', L, 1)):
    o = []
    for z in ZZ:
        g = G(z, b)[0]; r = []
        for w in range(5):
            i = ix(db[:32]); i[16] = w; k = np.arange(32) * 5 + i; r.append(g[np.ix_(k, k)].sum())
        o.append(r)
    o = np.array(o); print('L0 H16', nm, o.sum(0).round(1).tolist(), '4 bit worse than 3 bit in', int((o[:, 2] > o[:, 1]).sum()), 'of', len(o))
# (2) inversions per head, per period, own cost
for nm, c in (('short', cs), ('long early', sum(z['Oc'][:, ot(z), :, 0] for z in L)), ('long late', sum(z['Oc'][:, ot(z), :, 1] for z in L))):
    inv = c[:, 1:] > c[:, :-1]; cn = c * lam; print(nm, 'heads with an inversion', int(inv.any(1).sum()), 'by step 2>3 3>4 4>6 6>8', inv.sum(0).tolist(), '| share of residual-scaled 2-bit cost on those heads', round(float(cn[inv.any(1), 0].sum() / cn[:, 0].sum()), 3))
late = sum(z['Oc'][:, ot(z), :, 1] for z in L); inv = (late[:, 1:] > late[:, :-1]).any(1); print('layers of late-inverted heads', np.bincount(np.where(inv)[0] // 32, minlength=24).tolist())
# (3) plans judged late, cross-head Gram, residual scaled and raw
P = {'DB7': db, 'HX1017(report)': np.load(X + 'E-0187/code/bits_HX1017.npy').astype(int).ravel(), 'W5O': np.load(X + 'E-0190/code/bits_W5O.npy').astype(int).ravel(), 'attempt2 (provisional)': GW.plan(cs * lam)}
np.save('/login-scratch/claude-9112/s/745504671245/scratchpad/bits_a2prov.npy', P['attempt2 (provisional)'])
def ev(b, bin_, scale):
    i = ix(b).reshape(24, 32); o = []
    for z in L:
        g = G(z, bin_); o.append([g[j][np.ix_(np.arange(32) * 5 + i[j], np.arange(32) * 5 + i[j])].sum() * (1 / h2[j] if scale else 1) for j in range(24)])
    return np.array(o)
for sc in (1, 0):
    for b_ in (0, 1):
        E = {n: ev(p, b_, sc) for n, p in P.items()}; print('scaled' if sc else 'absolute', 'early' if b_ == 0 else 'late', {n: (float('%.4g' % e.sum()), 'better than DB7 in', int((e.sum(1) < E['DB7'].sum(1)).sum()), 'of 8; layer 0 share', round(float(e[:, 0].sum() / e.sum()), 2)) for n, e in E.items()})
for n, p in P.items(): print(n, p.reshape(24, 32).mean(1).round(1).tolist())
