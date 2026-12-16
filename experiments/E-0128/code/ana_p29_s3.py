"""E-0128 p29 step 3 (H4): per-group decay statistics vs (gradient-rank - JSD-rank). cwd E-0128."""
import sys, numpy as np
sys.argv = ['mkjoint24', 'results/p24/costs24w16.npz', 'results/p29_scratch']
sys.path.insert(0, 'code'); import mkjoint24 as M
from scipy.stats import spearmanr, rankdata
d = np.load('results/probes/p29/decay.npz'); A = d['A_log']; B = d['dt_bias']
sp = lambda x: np.log1p(np.exp(x))
g0 = -np.exp(A) * sp(B)                  # log-decay per step at gate input a_t = 0 (softplus(dt_bias))
gid = np.zeros(768, int)
for j in range(24):
    for g in range(4): gid[j * 32 + M.rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
ld = g0.reshape(-1)                      # [768] layer-major (GDN layer j sorted by layer idx)
mem = -1 / np.expm1(ld) * 0 + 1 / (-ld)  # memory length (steps) = 1/(-log decay)
gl = np.array([np.mean(np.log(mem[gid == g])) for g in range(96)]); gmax = np.array([np.max(np.log(mem[gid == g])) for g in range(96)])
cs = np.load('results/calib118_cost.npz')['cost'] * 4.6e-4; gc = np.zeros((96, 6))
for h in range(768): gc[gid[h]] += cs[h]
SW = M.SW; SWI = M.SWI; stc = M.stc
def gw(bits): return np.array([bits[j * 32 + M.rank[j, g * 8]] for j in range(24) for g in range(4)])
g0w = gw(np.load('results/p26b/bits_DW82.npy')); gGw = gw(np.load('results/p27plans/bits_DG82.npy'))
diff = g0w != gGw
rng = np.random.default_rng(0)
def sps(x, y, n=2000):
    r = spearmanr(x, y).correlation; N = len(x); bs = []
    for _ in range(n):
        i = rng.integers(0, N, N); bs.append(spearmanr(x[i], y[i]).correlation)
    return r, np.nanstd(bs)
out = []; o = lambda s='': (print(s), out.append(s))
o(f'log-decay per step at a_t=0: median {np.median(ld):.3f}, range [{ld.min():.3f}, {ld.max():.3f}]; memory length 1/(-log decay) median {np.median(mem):.1f} steps, 10-90% {np.percentile(mem,10):.1f}-{np.percentile(mem,90):.1f}, max {mem.max():.0f}; heads with memory > 512 steps: {(mem>512).sum()}/768')
o(f'groups differing between DW82 and DG82: {int(diff.sum())}/96; DG82 wider in {int((gGw>g0w).sum())}, narrower in {int((gGw<g0w).sum())}')
o(f'differing groups: by layer {sorted(set(int(g)//4 for g in np.where(diff)[0]))}')
o('\n## Spearman (rho +- bootstrap SE) of group mean log memory length vs quantity')
rows = []
dw = (gGw - g0w).astype(float)       # + = gradient plan wider than JSD plan
rows.append(('width(DG82) - width(DW82), 24 differing groups', dw[diff], gl[diff]))
rows.append(('width(DG82) - width(DW82), all 96 groups', dw, gl))
for w in (2, 4, 6, 8):
    i = SW.index(w); gr = rankdata(gc[:, i]) ; jr = rankdata(stc[:, i])
    rows.append((f'grad-rank - JSD-rank of group cost at width {w}, all 96', gr - jr, gl))
    rows.append((f'grad-rank - JSD-rank at width {w}, 24 differing groups', (gr - jr)[diff], gl[diff]))
# plan-relevant: mean over widths 2..8 ranks
gr = np.mean([rankdata(gc[:, SW.index(w)]) for w in (2, 4, 6, 8)], 0); jr = np.mean([rankdata(stc[:, SW.index(w)]) for w in (2, 4, 6, 8)], 0)
rows.append(('grad-rank - JSD-rank (mean over widths 2-8), all 96', gr - jr, gl)); rows.append(('same, 24 differing', (gr - jr)[diff], gl[diff]))
rows.append(('log cost (gradient) at w4 vs memory, all 96', np.log(gc[:, 1]), gl)); rows.append(('log cost (JSD) at w4 vs memory, all 96', np.log(np.maximum(stc[:, 1], 1e-9)), gl))
rows.append(('log cost (gradient) at w8 vs memory', np.log(gc[:, 3]), gl)); rows.append(('log cost (JSD) at w8 vs memory', np.log(np.maximum(stc[:, 3], 1e-9)), gl))
o('| quantity | rho | SE |'); o('|---|---|---|')
for nm, y, x in rows:
    r, s = sps(np.asarray(x), np.asarray(y)); o(f'| {nm} | {r:+.2f} | {s:.2f} |')
# mean memory of groups narrowed vs widened by JSD plan
o('\nmean log10 memory length of groups: JSD plan narrower than gradient plan (' + str(int((g0w < gGw).sum())) + f'): {np.mean(gl[g0w<gGw])/np.log(10):.2f}; JSD wider ({int((g0w>gGw).sum())}): {np.mean(gl[g0w>gGw])/np.log(10):.2f}; same ({int((~diff).sum())}): {np.mean(gl[~diff])/np.log(10):.2f}; all: {np.mean(gl)/np.log(10):.2f}')
o('per-layer mean log10 memory: ' + ' '.join(f'L{j}:{np.mean(np.log10(mem[j*32:(j+1)*32])):.2f}' for j in range(24)))
open('results/probes/p29/step3.md', 'w').write('\n'.join(out))
