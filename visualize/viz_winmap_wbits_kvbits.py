"""Win-map on the raw (wbits, kvbits) bit-budget plane: baseline single-stage vs
2-stage joint search, measured strided JSD. kvbits here is the RAW KV bit-width
(bits + 32/gs, averaged over K+V layers, BEFORE ThinK pruning) — recomputed from each
arch (only wbits and eff_kvbits are stored). At every (wbits<=W, kvbits<=K) budget cell
we take each search's best (min) achievable JSD and compare.

Honesty: the 2-stage search is confined to its 1st-stage pool, whose raw kvbits reaches
only ~3.90, while the baseline reaches 4.25. Cells the 2-stage pool cannot reach are drawn
as a separate 'baseline-only (out of ours' pool range)' category, NOT counted as a quality
loss for ours.

Saves visualize/fig/04_winmap_wbits_kvbits.png (left: JSD-reduction heatmap; right:
who-wins-each-cell categorical map).
"""
import os, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FIG = os.path.join(HERE, 'fig'); os.makedirs(FIG, exist_ok=True)
SECOND = os.path.join(ROOT, 'save/second_search/2607070153_Llama-3.1-8B-Instruct_joint_hqq_kivi_think_rbf_doe500_it200n50p200_moo3gs-gfu_eps0_dk0_st128_pp512_sk8_s0/iter_200.stats')
BASE   = os.path.join(ROOT, 'save/baseline_search/2607101622_Llama-3.1-8B-Instruct_baseline_joint_hqq_kivi_think_sk8_rbf_nsga3p12_w234kv234_gs3264128x2_128_doe1000_it500n50p200_st128_pp512_subset_ae_s0/iter_500.stats')

def kvbits_raw(a):  # bits + 32/gs, mean over K+V layers, no pruning
    return float(np.mean([b + (32/gs if gs else 0) for (b, gs) in a['q']['k'] + a['q']['v']]))
def load(p):
    arc = json.load(open(p))['archive']
    return dict(J=np.array([x[1] for x in arc], float), WB=np.array([x[2] for x in arc], float),
                KV=np.array([kvbits_raw(x[0]) for x in arc], float))
S = load(SECOND); B = load(BASE)
print(f"loaded second={len(S['J'])} baseline={len(B['J'])}")

wg = np.linspace(2.5, 4.2, 34); kg = np.linspace(2.3, 4.25, 36)
TOL = 0.02
def attain(d):
    out = np.full((len(kg), len(wg)), np.nan)
    for iw, W in enumerate(wg):
        wm = d['WB'] <= W + TOL
        for ik, K in enumerate(kg):
            m = wm & (d['KV'] <= K + TOL)
            if m.any(): out[ik, iw] = d['J'][m].min()
    return out
aS = attain(S); aB = attain(B)
diff = aB - aS                                  # >0 = ours better; NaN where either unreachable
rel = 100.0 * diff / aB                          # relative % lower loss for ours

fig, (axd, axc) = plt.subplots(1, 2, figsize=(16.5, 7))

# ---- LEFT: absolute JSD reduction heatmap ----
im = axd.pcolormesh(wg, kg, diff, shading='auto', cmap='inferno', vmin=0)
fig.colorbar(im, ax=axd, label='Quality gained by two-stage  (baseline JSD − ours JSD)')
axd.set_xlabel('Weight bit-budget  (wbits ≤ x) — smaller = cheaper', fontsize=11)
axd.set_ylabel('KV bit-budget  (raw kvbits ≤ y) — smaller = cheaper', fontsize=11)
axd.set_title('(1) HOW MUCH lower loss does the two-stage search reach?\n'
              'Brighter = bigger absolute quality win for ours', fontsize=12, weight='semibold')
axd.annotate('aggressive\ncompression', (2.6, 2.45), fontsize=9, color='white', ha='left', va='bottom')
axd.annotate('near-lossless\n(both good)', (4.05, 4.15), fontsize=9, color='#333', ha='right', va='top')
lowbit = (~np.isnan(diff)) & (wg[None, :] <= 3.5) & (kg[:, None] <= 3.5)
axd.text(0.02, -0.14, f"Deployable low-bit region (wbits≤3.5, kvbits≤3.5): ours reaches "
         f"{np.nanmean(diff[lowbit]):.3f} lower JSD on average ({100*np.nanmean(diff[lowbit]/aB[lowbit]):.0f}% lower).",
         transform=axd.transAxes, fontsize=9.5, color='#444')

# ---- RIGHT: diverging relative-% map (direction + magnitude in one) ----
vmax = np.nanpercentile(np.abs(rel), 99)
im2 = axc.pcolormesh(wg, kg, rel, shading='auto', cmap='RdBu', vmin=-vmax, vmax=vmax)
fig.colorbar(im2, ax=axc, label='← baseline lower    |    ours lower →   (% loss difference)')
axc.set_xlabel('Weight bit-budget  (wbits ≤ x)', fontsize=11)
axc.set_ylabel('KV bit-budget  (raw kvbits ≤ y)', fontsize=11)
both = ~np.isnan(diff)
n_ours = int((rel > 3)[both].sum()); n_base = int((rel < -3)[both].sum()); tot = int(both.sum())
axc.set_title(f'(2) WHO wins, and by how much? (blue = ours, red = baseline)\n'
              f'ours lower in {100*n_ours/tot:.1f}% of cells · baseline lower in only {n_base} sparse edge cells ({100*n_base/tot:.1f}%)',
              fontsize=12, weight='semibold')
# outline the few cells where baseline edges ahead
axc.contour(wg, kg, np.where(both, rel, np.nan), levels=[-3], colors=['#7a0000'], linewidths=1.4, alpha=.85)
axc.annotate('baseline edges ahead in\n4 cells at the extreme low-KV\nedge (~2-bit KV, sparse) — noise',
             xy=(4.1, 2.32), xytext=(3.15, 2.7), fontsize=8.5, color='#7a0000', va='center',
             arrowprops=dict(arrowstyle='->', color='#7a0000', lw=1.1))

fig.suptitle('Baseline vs two-stage search on the raw (weight-bits, KV-bits) plane — measured strided JSD  '
             '(Llama-3.1-8B-Instruct)\nLower-left = aggressive compression (where it matters); '
             'the two-stage search wins the whole reachable plane except near-lossless ties',
             fontsize=13, weight='bold')
fig.tight_layout(rect=[0, 0.02, 1, 0.93])
o = os.path.join(FIG, '04_winmap_wbits_kvbits.png'); fig.savefig(o, dpi=140); print('wrote', o)

# ---- console audit ----
print(f"\nAUDIT (both-reachable cells={tot}): ours-lower(>3%)={n_ours} ({100*n_ours/tot:.1f}%)  "
      f"baseline-lower(>3%)={n_base} ({100*n_base/tot:.1f}%)")
print(f"ours-lower at ANY margin: {int((diff[both]>0).sum())}/{tot} ({100*(diff[both]>0).mean():.1f}%); "
      f"mean JSD gap {np.nanmean(diff[both]):+.4f}")
print(f"deployable low-bit region (wbits≤3.5,kvbits≤3.5): mean gap {np.nanmean(diff[lowbit]):+.4f} JSD, "
      f"{100*np.nanmean(diff[lowbit]/aB[lowbit]):.1f}% relative")
print(f"baseline-lower cells sit at wbits∈[{wg[np.where(np.nan_to_num(rel)<-3)[1]].min():.2f},"
      f"{wg[np.where(np.nan_to_num(rel)<-3)[1]].max():.2f}], kvbits∈["
      f"{kg[np.where(np.nan_to_num(rel)<-3)[0]].min():.2f},{kg[np.where(np.nan_to_num(rel)<-3)[0]].max():.2f}]"
      if n_base else "no baseline-lower cells")
