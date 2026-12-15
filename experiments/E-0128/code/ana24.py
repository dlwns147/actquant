"""E-0128 p24 step 2 report: noise floor / within-2SE / negative fraction per bin (KV, state by width) for costs24 vs p9 costs9 + Spearman.
usage: python3 code/ana24.py results/p24/costs24.npz results/p9/costs9.npz"""
import sys, numpy as np
A = np.load(sys.argv[1]); B = np.load(sys.argv[2])
def rk(x): return np.argsort(np.argsort(x)).astype(float)
def sp(a, b):
    m = np.isfinite(a) & np.isfinite(b); a, b = rk(a[m]), rk(b[m]); return float(np.corrcoef(a, b)[0, 1])
def stats(Z, tag):
    print(f'== {tag}: n_valid per bin {Z["n_valid"].tolist()}')
    for w in range(4):
        kv, kse = Z['kv'][w].ravel(), Z['kv_se'][w].ravel(); st, sse = Z['st'][w][:, 1:].ravel(), Z['st_se'][w][:, 1:].ravel()
        f = lambda a, s: f'median SE {np.median(s):.2e} within2SE {(np.abs(a) < 2 * s).mean():.2f} neg {(a < 0).mean():.2f}'
        print(f'bin {w}: KV(48)  {f(kv, kse)} | state(480) {f(st, sse)}')
        print('   state by width 16/8/6/4/2: ' + ' ; '.join(f'mean {Z["st"][w][:, j].mean():+.2e} w2SE {(np.abs(Z["st"][w][:, j]) < 2 * Z["st_se"][w][:, j]).mean():.2f} neg {(Z["st"][w][:, j] < 0).mean():.2f}' for j in range(1, 6)))
        print('   KV by width 4/3/2: ' + ' ; '.join(f'mean {Z["kv"][w][:, j].mean():+.2e} w2SE {(np.abs(Z["kv"][w][:, j]) < 2 * Z["kv_se"][w][:, j]).mean():.2f}' for j in range(3)))
stats(A, 'p24 (120 traces)'); stats(B, 'p9 (40 traces)')
print('== Spearman p24 vs p9 (per bin)')
for w in range(4):
    print(f'bin {w}: KV {sp(A["kv"][w].ravel(), B["kv"][w].ravel()):.3f}  state(all widths<32) {sp(A["st"][w][:, 1:].ravel(), B["st"][w][:, 1:].ravel()):.3f}  ' + ' '.join(f'w{x} {sp(A["st"][w][:, j], B["st"][w][:, j]):.2f}' for j, x in zip(range(1, 6), (16, 8, 6, 4, 2))))
