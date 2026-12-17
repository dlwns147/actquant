"""E-0128 p69 smoke table: ana_p69.py <cells dir>. JSD(ref,cell) per window = mean over the 512 scored tokens; SE over 128 windows; paired diff vs the same head's w16 cell. Units e-5."""
import sys, glob, os, numpy as np
d = sys.argv[1]; C = {}
for f in glob.glob(f'{d}/PLAN_S_*_m1000_s128.npz'):
    t = os.path.basename(f).split('_m1000')[0][5:]; C[t] = np.load(f)['jsd'].mean(1).astype(np.float64)
def ms(x): return x.mean() * 1e5, x.std(ddof=1) / np.sqrt(len(x)) * 1e5
heads = sorted({tuple(t.split('_')[1:3]) for t in C}, key=lambda h: (int(h[0]), int(h[1])))
print('head | w32(must be 0) | direct JSD e-5 (SE) for w16 w8 w4 w3 w2 | paired diff vs w16 e-5 (SE) [z] for w8 w4 w3 w2')
for j, h in heads:
    k = lambda w: f'S_{j}_{h}_{w}'; row = [f'L{j}h{h}']
    row.append('%.3g' % C[k(32)].mean() if k(32) in C else '-')
    row.append(' '.join('%.3g(%.2g)' % ms(C[k(w)]) if k(w) in C else '-' for w in (16, 8, 4, 3, 2)))
    out = []
    for w in (8, 4, 3, 2):
        if k(w) in C and k(16) in C:
            x = C[k(w)] - C[k(16)]; m, s = ms(x); out.append('%+.3g(%.2g)[%.1f]' % (m, s, m / s))
        else: out.append('-')
    row.append(' '.join(out)); print(' | '.join(row))
