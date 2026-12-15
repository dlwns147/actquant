"""p26 Part B step 5: diff the state plans of (J72,JW72) and (D82,DW82): per-layer bits, differing heads, unit costs (gradient Eq.8 x alpha vs JSD per length bin). cwd E-0128, numpy only."""
import numpy as np, json, sys
sys.path.insert(0, 'code'); import enc128 as E
rank = E.load_rank('results/calib128.npz'); SW = [2, 4, 6, 8, 16, 32]
cs = np.load('results/calib118_cost.npz')['cost'] * 4.6e-4          # gradient head costs [768, widths 2..32] x alpha (builder scale)
P = np.load('results/p24/costs24w16.npz'); st = P['st']                # [4 bins, 96 groups, widths 32,16,8,6,4,2]
SWI = {32: 0, 16: 1, 8: 2, 6: 3, 4: 4, 2: 5}
stj = np.maximum(st, 0); stj[:, :, 0] = 0
gid = np.zeros(768, int)                                                # head -> group id (4 per GDN layer, by rank)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
def jsd_cost(bits, b): return sum(stj[b, gid[h], SWI[int(bits[h])]] / 8.0 for h in range(768))   # per-head share of the group cost at the head's own width
def grad_cost(bits): return sum(cs[h, SW.index(int(bits[h]))] for h in range(768))
pl = {'J72': 'results/p12/plans/bits_JOINT72.npy', 'JW72': 'results/p24/plans_w16b/bits_JOINT72.npy', 'D82': 'results/p12/plans/bits_K3D82.npy', 'DW82': 'results/p26b/bits_DW82.npy'}
B = {k: np.load(v) for k, v in pl.items()}
out = []; o = lambda s='': (print(s), out.append(s))
for a, b in (('J72', 'JW72'), ('D82', 'DW82')):
    x, y = B[a], B[b]; o(f'## {a} (gradient cost) vs {b} (JSD cost)')
    o(f'width histogram {a}: ' + str({w: int((x == w).sum()) for w in SW}) + f'; {b}: ' + str({w: int((y == w).sum()) for w in SW}))
    o(f'heads with different width: {(x != y).sum()} / 768; {b} wider: {(y > x).sum()}, narrower: {(y < x).sum()}')
    ug = [len(set(x[gid == g].tolist())) for g in range(96)]; o(f'{a} groups (8 heads by rank) with mixed widths: {sum(u > 1 for u in ug)} / 96 (JSD plans are group-uniform by construction: {b} mixed {sum(len(set(y[gid == g].tolist())) > 1 for g in range(96))})')
    o('per-layer mean bits (layer: a / b): ' + ' '.join(f'{j}:{x[j*32:(j+1)*32].mean():.1f}/{y[j*32:(j+1)*32].mean():.1f}' for j in range(24)))
    d = (y.astype(float) - x)
    top = np.argsort(-np.abs(d.reshape(24, 32).sum(1)))[:6]; o('layers with largest summed bit difference (b-a): ' + ', '.join(f'L{j}:{d.reshape(24,32)[j].sum():+.0f}' for j in sorted(top)))
    # cost of differing heads
    dh = np.where(x != y)[0]
    o(f'gradient cost (alpha x Eq.8) total: {a} {grad_cost(x):.3e}, {b} {grad_cost(y):.3e}; over differing heads only: {sum(cs[h, SW.index(int(x[h]))] for h in dh):.3e} / {sum(cs[h, SW.index(int(y[h]))] for h in dh):.3e}')
    for bi, nm in enumerate(['0-2K', '2-4K', '4-8K', '8-16K']):
        o(f'JSD cost bin {nm}: total {a} {jsd_cost(x, bi):.3e}, {b} {jsd_cost(y, bi):.3e}; differing heads only {sum(stj[bi, gid[h], SWI[int(x[h])]] / 8 for h in dh):.3e} / {sum(stj[bi, gid[h], SWI[int(y[h])]] / 8 for h in dh):.3e}')
    # who gains: heads the JSD plan narrows vs widens, their cost under each measure
    for nm, sel in (('narrowed by JSD plan', d < 0), ('widened by JSD plan', d > 0)):
        hs = np.where(sel)[0]
        if len(hs): o(f'{nm}: {len(hs)} heads, mean width {x[hs].mean():.1f}->{y[hs].mean():.1f}; grad cost at {a} width {sum(cs[h, SW.index(int(x[h]))] for h in hs):.2e} -> at {b} width {sum(cs[h, SW.index(int(y[h]))] for h in hs):.2e}; JSD cost (all bins weighted equally) {np.mean([sum(stj[bi, gid[h], SWI[int(x[h])]]/8 for h in hs) for bi in range(4)]):.2e} -> {np.mean([sum(stj[bi, gid[h], SWI[int(y[h])]]/8 for h in hs) for bi in range(4)]):.2e}')
    o()
# unit-cost scale and rank agreement per width: Spearman between gradient group cost and JSD group cost per bin
from scipy.stats import spearmanr
o('## group-level agreement of the two cost tables (96 groups, 8-head gradient sums vs JSD, per bin, per width)')
gc = np.zeros((96, 6))
for h in range(768): gc[gid[h]] += cs[h]
for bi, nm in enumerate(['0-2K', '2-4K', '4-8K', '8-16K']):
    r = [spearmanr(gc[:, k], stj[bi, :, SWI[w]]).correlation for k, w in enumerate(SW) if w != 32]
    o(f'bin {nm}: Spearman by width (2,4,6,8,16): ' + ' '.join(f'{v:.2f}' for v in r) + f'; sum over groups gradient/JSD at w2: {gc[:,0].sum():.2e}/{stj[bi,:,5].sum():.2e}, w8: {gc[:,3].sum():.2e}/{stj[bi,:,2].sum():.2e}')
open('results/p26b/step5.md', 'w').write('\n'.join(out))
