"""p37 E analysis (login node). usage: python3 code/ana_p37_E.py <E_state.npz> <out.md>"""
import sys, numpy as np
sys.path.insert(0, 'code'); import enc128 as E
d = np.load(sys.argv[1], allow_pickle=True); out = []; o = lambda s='': (print(s), out.append(s))
pos = d['pos']; ng = d['n_gen']
bg = np.load('results/p32/bits_DG82_K3.npy'); bw = np.load('results/p26b/bits_DW82.npy'); rank = E.load_rank('results/calib128.npz')
gid = np.zeros(768, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
gdg = np.array([bg[gid == k][0] for k in range(96)]); gdw = np.array([bw[gid == k][0] for k in range(96)])
assert all(len(set(bg[gid == k])) == 1 and len(set(bw[gid == k])) == 1 for k in range(96))
diff = np.nonzero(gdg != gdw)[0]; o(f'groups with different width: {len(diff)} (heads {8*len(diff)}); DG82 − DW82 width: mean {np.mean(gdg[diff]-gdw[diff]):+.2f}; DG wider in {int((gdg[diff]>gdw[diff]).sum())}, DW wider in {int((gdg[diff]<gdw[diff]).sum())}')
for nm in ('absmax', 'rms', 'rowmax'):
    A = d[nm]  # [trace,pos,24,32]
    o(f'\n### {nm}: median over traces of the per-head value; growth = ratio pos / 1K')
    ok = ~np.isnan(A).any((0, 2, 3)); 
    for pi, P in enumerate(pos):
        if not ok[pi]: o(f'- {P}: not available in all traces (n_gen min {ng.min()})'); continue
        v = A[:, pi].mean(0).reshape(768); v1 = A[:, 0].mean(0).reshape(768)
        o(f'- pos {P}: all-head mean {v.mean():.4g}, median {np.median(v):.4g}, p99 {np.percentile(v,99):.4g}; ratio to 1K: mean {np.mean(v/v1):.3f}, median {np.median(v/v1):.3f}, p99 {np.percentile(v/v1,99):.3f}')
    # correlation of growth with width difference over differing groups
    last = max(pi for pi in range(len(pos)) if ok[pi])
    for pi in range(1, last + 1):
        v = A[:, pi].mean(0).reshape(768); v1 = A[:, 0].mean(0).reshape(768)
        grow_g = np.array([np.log(v[gid == k] / v1[gid == k]).mean() for k in range(96)]); lvl_g = np.array([np.log(v[gid == k]).mean() for k in range(96)])
        dw = (gdg - gdw)[diff]
        from scipy.stats import spearmanr
        r1, p1 = spearmanr(grow_g[diff], dw); r2, p2 = spearmanr(lvl_g[diff], dw)
        o(f'  pos {pos[pi]}: over {len(diff)} differing groups, spearman(log-growth vs 1K, DG−DW width) = {r1:+.2f} (p {p1:.2f}); spearman(log level, width diff) = {r2:+.2f} (p {p2:.2f}); mean log-growth DG-wider groups {grow_g[diff][dw>0].mean():+.3f} (n {int((dw>0).sum())}) vs DW-wider {grow_g[diff][dw<0].mean():+.3f} (n {int((dw<0).sum())})')
        # all 96 groups: does growth relate to the width either plan assigns?
        r3 = spearmanr(grow_g, gdg)[0]; r4 = spearmanr(grow_g, gdw)[0]
        o(f'  pos {pos[pi]}: all 96 groups spearman(growth, DG width) {r3:+.2f}, (growth, DW width) {r4:+.2f}')
open(sys.argv[2], 'w').write('\n'.join(out))
