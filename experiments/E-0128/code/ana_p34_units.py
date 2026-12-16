"""E-0128 p34 step 3: W16-trace state group costs vs p24 table (W4-generated traces), Spearman per width, DP plan vs DW82 / DG82 per group.
usage: ana_p34_units.py <old costs24w16.npz> <new costs34.npz> <bits_DW82.npy> <bits_DG82.npy> <bits_new.npy> <plans12.json> <out.md>"""
import sys, json, numpy as np
O = np.load(sys.argv[1]); N = np.load(sys.argv[2]); bDW = np.load(sys.argv[3]); bDG = np.load(sys.argv[4]); bN = np.load(sys.argv[5]); P = json.load(open(sys.argv[6])); out = []
o = lambda s='': (print(s), out.append(s))
rk = lambda x: np.argsort(np.argsort(x)).astype(float)
sp = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float('nan')
wn = {1: 16, 2: 8, 3: 6, 4: 4, 5: 2}
o('n valid traces per length bin (0-2K,2-4K,4-8K,8-16K): old %s new %s' % (O['n_valid'].tolist(), N['n_valid'].tolist()))
o('Spearman of 96 group costs, new (W16 traces) vs old (p24), per width and bin; and weighted-over-bins (p10 length weights)')
wt = np.array(P['wt']); o('| width | bin0 | bin1 | bin2 | bin3 | bin-weighted (clip>=0) |'); o('|---|---|---|---|---|---|')
for j in range(1, 6):
    r = [sp(O['st'][w][:, j], N['st'][w][:, j]) for w in range(4)]
    a = np.maximum(np.einsum('b,bg->g', wt, O['st'][:, :, j]), 0); b = np.maximum(np.einsum('b,bg->g', wt, N['st'][:, :, j]), 0)
    o(f'| {wn[j]} | ' + ' | '.join(f'{x:.2f}' for x in r) + f' | {sp(a, b):.2f} |')
for tag, Z in (('old p24', O), ('new W16 traces', N)):
    for w in range(4):
        s = Z['st'][w][:, 1:].ravel(); se = Z['st_se'][w][:, 1:].ravel(); o(f'{tag} bin {w}: state median SE {np.median(se):.2e}, within 2 SE {(np.abs(s) < 2 * se).mean():.2f}, negative {(s < 0).mean():.2f}')
o('weighted-cost total per width (sum over 96 groups, x1e-6): ' + ' '.join(f'w{wn[j]} old {np.maximum(np.einsum("b,bg->g", wt, O["st"][:, :, j]), 0).sum()*1e6:.1f} new {np.maximum(np.einsum("b,bg->g", wt, N["st"][:, :, j]), 0).sum()*1e6:.1f};' for j in range(1, 6)))
g = lambda b: np.array([b[32 * j + 0:32 * j + 32] for j in range(24)])
o('')
r = P['res']['K3D82']; o(f'DW16_82 plan: state bytes {r["state_bytes"]}, mean peak {r["mean_peak"]:.3f} MB, state width hist {r["state_hist"]}, predicted JSD sum {r["pred_jsd"]:.3e}')
o(f'heads whose width differs (of 768): DW16_82 vs DW82 {(bN != bDW).sum()}, DW16_82 vs DG82 {(bN != bDG).sum()}, DW82 vs DG82 {(bDW != bDG).sum()}')
import enc128 as E; E.set_ring('code/reservation.json'); rank = E.load_rank('results/calib128.npz')
def grp(b): return np.array([b[32 * j + rank[j, 8 * g:8 * g + 8][0]] for j in range(24) for g in range(4)])
a, b, c = grp(bN), grp(bDW), grp(bDG)
o(f'groups (of 96) that differ: DW16_82 vs DW82 {(a != b).sum()}, DW16_82 vs DG82 {(a != c).sum()}, DW82 vs DG82 {(b != c).sum()}; DW16_82 agrees with DG82 where DW82 differs from DG82: {((a == c) & (b != c)).sum()} of {(b != c).sum()}')
open(sys.argv[7], 'w').write('\n'.join(out))
