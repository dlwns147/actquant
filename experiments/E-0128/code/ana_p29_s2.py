"""E-0128 p29 step 2 (H3): fraction of 96 group JSD costs within 2 SE of 0 per width (per bin and bin-weighted); DW82 DP recomputed with noisy cells replaced. cwd E-0128, numpy."""
import sys, json, numpy as np
sys.argv = ['mkjoint24', 'results/p24/costs24w16.npz', 'results/p29_scratch']
sys.path.insert(0, 'code'); import mkjoint24 as M
from scipy.stats import spearmanr
P = np.load('results/p24/costs24w16.npz'); st, se = P['st'], P['st_se']      # [4,96,6] widths 32,16,8,6,4,2
wt = np.array(M.wt); SWI = M.SWI; SW = M.SW
out = []; o = lambda s='': (print(s), out.append(s))
# bin-weighted raw (pre-clip) cost and SE
raw = np.einsum('b,bgx->gx', wt, st); rse = np.sqrt(np.einsum('b,bgx->gx', wt ** 2, se ** 2))
o('bin weights ' + str(wt.round(3)))
o('## fraction of 96 groups with |JSD cost| < 2 SE (SE from st_se)')
o('| width | bin 0-2K | 2-4K | 4-8K | 8-16K | bin-weighted | weighted raw cost <= 0 | median cost | median SE |'); o('|---|---|---|---|---|---|---|---|---|')
for w in (2, 4, 6, 8, 16):
    k = SWI[w]; fb = [(np.abs(st[b, :, k]) < 2 * se[b, :, k]).mean() for b in range(4)]
    o(f'| {w} | ' + ' | '.join(f'{x:.2f}' for x in fb) + f' | {(np.abs(raw[:, k]) < 2 * rse[:, k]).mean():.2f} | {(raw[:, k] <= 0).mean():.2f} | {np.median(raw[:, k]):.2e} | {np.median(rse[:, k]):.2e} |')
# gradient group cost in the DP order (stc order SW=2,4,6,8,16,32)
cs = np.load('results/calib118_cost.npz')['cost'] * 4.6e-4
gid = np.zeros(768, int)
for j in range(24):
    for g in range(4): gid[j * 32 + M.rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
gc = np.zeros((96, 6))
for h in range(768): gc[gid[h]] += cs[h]
noisy = np.zeros((96, 6), bool)
for i, w in enumerate(SW):
    if w == 32: continue
    noisy[:, i] = np.abs(raw[:, SWI[w]]) < 2 * rse[:, SWI[w]]
bits0 = np.load('results/p26b/bits_DW82.npy'); bitsG = np.load('results/p27plans/bits_DG82.npy')
def solve(stc):
    M.stc = stc
    b, Wk, tt = M.joint(82.18, 3)
    return b
base = M.stc.copy()
rep = solve(base); o(f'\nreproduce DW82: heads differing from results/p26b/bits_DW82.npy = {(rep != bits0).sum()} / 768')
def gw(bits): return np.array([bits[j * 32 + M.rank[j, g * 8]] for j in range(24) for g in range(4)])
g0, gG = gw(bits0), gw(bitsG)
o(f'DW82 vs DG82: groups with different width {int((g0 != gG).sum())}/96 (DG82 is per-group uniform: {all(len(set(bitsG[gid==g].tolist()))==1 for g in range(96))})')
variants = {}
v = base.copy(); v[noisy] = 0; v = v.copy(); variants['noisy->0 (merge: no penalty)'] = v
# isotonic after replacement
def iso(v):
    v = v.copy()
    for g in range(96):
        for j in range(1, 6): v[g, j] = max(v[g, j], v[g, j - 1] * 0 + v[g, j]) if False else v[g, j]
    return v
# gradient-rank-matched: per width, noisy cell takes the JSD value (among that width's 96 cells) at its gradient rank
v = base.copy()
for i, w in enumerate(SW):
    if w == 32 or not noisy[:, i].any(): continue
    srt = np.sort(base[:, i]); rk = np.argsort(np.argsort(gc[:, i]))          # rank by gradient cost (0 = smallest)
    v[noisy[:, i], i] = srt[rk[noisy[:, i]]]
variants['noisy->gradient-rank-matched JSD value'] = v
# fully gradient-rank-matched at 8,16 only
v = base.copy()
for i, w in enumerate(SW):
    if w in (8, 16): srt = np.sort(base[:, i]); v[:, i] = srt[np.argsort(np.argsort(gc[:, i]))]
variants['all cells at 8,16 bits gradient-rank-matched'] = v
# noise-floor: set widths 8 and 16 all to 0 (any plan at >= 8 bits has no penalty)
v = base.copy(); v[:, 3] = 0; v[:, 4] = 0; variants['8,16-bit costs -> 0'] = v
for k, v in variants.items():
    for j in range(96):   # keep non-increasing in width (as builder)
        for t in range(1, 6): v[j, t] = min(v[j, t], v[j, t - 1]) if False else v[j, t]
    b = solve(v); gb = gw(b)
    o(f'\n### {k}: noisy cells {int(noisy.sum())}; groups changed vs DW82: {int((gb != g0).sum())}/96 ({int((b != bits0).sum())} heads); vs DG82 differing groups {int((gb != gG).sum())} (DW82: {int((g0 != gG).sum())}); hist {{w: n}} {({w: int((gb == w).sum()) for w in SW})}')
o('\nnoisy-cell counts per width: ' + str({w: int(noisy[:, i].sum()) for i, w in enumerate(SW)}))
open('results/probes/p29/step2.md', 'w').write('\n'.join(out))
# ---- per-bin noise handling: bins with |cost| < 2 SE replaced BEFORE bin weighting (then clip >= 0, isotonic as builder)
def build_stc(stb):
    stg = np.einsum('b,bgx->gx', wt, stb); stg = np.maximum(stg, 0); stg[:, 0] = 0
    for g in range(96):
        for j in range(2, 6): stg[g, j] = max(stg[g, j], stg[g, j - 1])
    return stg[:, [SWI[w] for w in SW]]
o('\n## per-bin noise replacement (cells with |cost| < 2 SE in a bin, before bin weighting)')
chk = build_stc(st); o(f'check builder reproduces stc: max abs diff {np.abs(chk - base).max():.2e}')
nz = np.abs(st) < 2 * se; nz[:, :, 0] = False
o('noisy cells (bin x group x width) per width 2,4,6,8,16: ' + str([int(nz[:, :, SWI[w]].sum()) for w in (2, 4, 6, 8, 16)]) + ' of 384 each')
s1 = st.copy(); s1[nz] = 0
gcw = {}
s2 = st.copy()
for b in range(4):
    for w in (2, 4, 6, 8, 16):
        k = SWI[w]; i = SW.index(w); m = nz[b, :, k]
        if not m.any(): continue
        srt = np.sort(st[b, :, k]); rk = np.argsort(np.argsort(gc[:, i])); s2[b, m, k] = srt[rk[m]]
# only bins 1-3 (long): drop bin 0 weight
wt3 = wt.copy(); wt3[0] = 0; wt3 /= wt3.sum()
def build3(stb):
    stg = np.einsum('b,bgx->gx', wt3, stb); stg = np.maximum(stg, 0); stg[:, 0] = 0
    for g in range(96):
        for j in range(2, 6): stg[g, j] = max(stg[g, j], stg[g, j - 1])
    return stg[:, [SWI[w] for w in SW]]
for k, v in {'per-bin noisy -> 0': build_stc(s1), 'per-bin noisy -> gradient-rank-matched': build_stc(s2), 'bins 2-4K..16K only (bin 0 weight 0), raw': build3(st), 'bins 1-3 only, noisy -> 0': build3(s1)}.items():
    b = solve(v); gb = gw(b)
    o(f'### {k}: groups changed vs DW82 {int((gb != g0).sum())}/96 ({int((b != bits0).sum())} heads); differing groups vs DG82 {int((gb != gG).sum())} (DW82: {int((g0 != gG).sum())}); hist {({w: int((gb == w).sum()) for w in SW})}')
open('results/probes/p29/step2.md', 'w').write('\n'.join(out))
