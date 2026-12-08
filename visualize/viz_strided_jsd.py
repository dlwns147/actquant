"""Visualize 1st-stage (representative per-axis product) vs 2nd-stage (joint search)
strided JSD loss, using the CONFOUND-FREE measured joint JSD inside the 2nd-stage
archive: DOE (first n_doe) = FrontierProductSampling = the per-axis Pareto-front
PRODUCT = "representative configs assembled from the 1st-stage search"; the evolved
tail = what the 2nd-stage joint search additionally found. Both carry REAL measured
joint JSD, same W-method (hqq), same eval protocol -> a clean apples-to-apples test.

Outputs (into this dir):
  strided_jsd_1st_vs_2nd.png   2x2: axis slices + full scatter + per-bin bars(+bootstrap)
  strided_jsd_diff_map.png     heatmap of best-achievable-JSD improvement over budget plane
"""
import os, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SS = os.path.join(ROOT, 'save/second_search/2607050141_Llama-3.1-8B-Instruct_joint_hqq_kivi_think_rbf_doe500_it200n50p200_moo3gs-gfu_eps0.3_dk200_st128_pp512_sk8_s0/iter_200.stats')
N_DOE = 500
rng = np.random.default_rng(0)

arc = json.load(open(SS))['archive']
J  = np.array([x[1] for x in arc])
WB = np.array([x[2] for x in arc])
EK = np.array([x[3] for x in arc])
doe = np.arange(len(arc)) < N_DOE      # True = 1st-stage product (representative)

def lower_env(x, y, xr):
    """min y for points with x in each bin center of xr (returns nan where empty)."""
    out = np.full(len(xr)-1, np.nan)
    for i in range(len(xr)-1):
        m = (x >= xr[i]) & (x < xr[i+1])
        if m.any(): out[i] = y[m].min()
    cx = 0.5*(xr[:-1]+xr[1:])
    return cx, out

# ---------------- Figure 1 : 2x2 ----------------
fig, ax = plt.subplots(2, 2, figsize=(15, 11))

# (A) KV-compression axis at a fixed weight slice (wbits ~ 4) -> clean 1D
wsl = (WB >= 3.9)
er = np.linspace(1.0, 4.3, 23)
for mask, c, lab in [(doe & wsl, 'tab:blue', '1st-stage product (representative)'),
                     (~doe & wsl, 'tab:orange', '2nd-stage joint search')]:
    ax[0,0].scatter(EK[mask], J[mask], s=10, alpha=0.35, color=c)
    cx, ev = lower_env(EK[mask], J[mask], er)
    ax[0,0].plot(cx, ev, '-o', ms=3, color=c, lw=2, label=lab+' (min)')
ax[0,0].set_xlabel('eff_kvbits (KV budget)'); ax[0,0].set_ylabel('measured strided JSD')
ax[0,0].set_title('(A) wbits >= 3.9 slice: JSD vs KV budget'); ax[0,0].set_yscale('log')
ax[0,0].legend(); ax[0,0].grid(alpha=.3)

# (B) weight axis at a fixed KV slice (eff_kvbits ~ 4) -> clean 1D
ksl = (EK >= 3.75)
wr = np.linspace(2.2, 4.25, 20)
for mask, c, lab in [(doe & ksl, 'tab:blue', '1st-stage product (representative)'),
                     (~doe & ksl, 'tab:orange', '2nd-stage joint search')]:
    ax[0,1].scatter(WB[mask], J[mask], s=10, alpha=0.35, color=c)
    cx, ev = lower_env(WB[mask], J[mask], wr)
    ax[0,1].plot(cx, ev, '-o', ms=3, color=c, lw=2, label=lab+' (min)')
ax[0,1].set_xlabel('wbits (weight budget)'); ax[0,1].set_ylabel('measured strided JSD')
ax[0,1].set_title('(B) eff_kvbits >= 3.75 slice: JSD vs weight budget'); ax[0,1].set_yscale('log')
ax[0,1].legend(); ax[0,1].grid(alpha=.3)

# (C) full scatter, colored by source
ax[1,0].scatter(EK[doe], J[doe], s=12, alpha=.5, color='tab:blue', label='1st-stage product (representative)')
ax[1,0].scatter(EK[~doe], J[~doe], s=8, alpha=.25, color='tab:orange', label='2nd-stage joint search')
ax[1,0].set_xlabel('eff_kvbits'); ax[1,0].set_ylabel('measured strided JSD')
ax[1,0].set_title('(C) all archs (both weight budgets pooled)'); ax[1,0].set_yscale('log')
ax[1,0].legend(); ax[1,0].grid(alpha=.3)

# (D) per-(w,kv) bin: representative-min vs joint-min + bootstrap significance
targets = [(w, kv) for w in (3.0, 3.5, 4.0) for kv in (1.5, 2.25, 3.0, 3.75)]
tol = 0.02
labs, dmins, fmins, ps = [], [], [], []
for w, kv in targets:
    m = (WB <= w+tol) & (EK <= kv+tol)
    md = m & doe
    if md.sum() < 3 or m.sum() < md.sum()+5:
        continue
    dj = J[md].min(); fj = J[m].min()
    Jm = J[m]; nd = int(md.sum())
    boot = np.array([Jm[rng.choice(len(Jm), nd, replace=False)].min() for _ in range(2000)])
    p = (boot <= dj + 1e-9).mean()   # high p -> joint genuinely better (not sample size)
    labs.append(f'({w:.1f},{kv:.2f})'); dmins.append(dj); fmins.append(fj); ps.append(p)
xpos = np.arange(len(labs))
ax[1,1].bar(xpos-0.2, dmins, 0.4, color='tab:blue', label='1st (representative) min JSD')
ax[1,1].bar(xpos+0.2, fmins, 0.4, color='tab:orange', label='2nd (joint) min JSD')
for i, p in enumerate(ps):
    mark = '***' if p > 0.95 else ('*' if p > 0.6 else '~0')
    ax[1,1].text(i, max(dmins[i], fmins[i])+0.008, mark, ha='center', fontsize=10,
                 color=('red' if p > 0.95 else 'gray'))
ax[1,1].set_xticks(xpos); ax[1,1].set_xticklabels(labs, rotation=45, ha='right', fontsize=8)
ax[1,1].set_ylabel('min measured strided JSD')
ax[1,1].set_title('(D) per (wbits,eff_kvbits) budget: min JSD\n*** = joint truly better (bootstrap p>0.95); ~0 = tie (sample-size)')
ax[1,1].legend(); ax[1,1].grid(alpha=.3, axis='y')

fig.suptitle('Strided JSD loss: 1st-stage representative product vs 2nd-stage joint search '
             '(Llama-3.1-8B-Instruct, real measured joint JSD)', fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.98])
out1 = os.path.join(HERE, 'strided_jsd_1st_vs_2nd.png')
fig.savefig(out1, dpi=130); print('wrote', out1)

# ---------------- Figure 2 : difference map over budget plane ----------------
Wg = np.linspace(2.5, 4.2, 26)
Kg = np.linspace(1.2, 4.25, 30)
diff = np.full((len(Kg), len(Wg)), np.nan)   # DOE_bestJSD - FULL_bestJSD  (>=0)
doe_best = np.full_like(diff, np.nan)
for iw, W in enumerate(Wg):
    for ik, K in enumerate(Kg):
        m = (WB <= W+0.02) & (EK <= K+0.02)
        md = m & doe
        if md.sum() >= 1 and m.sum() >= 1:
            d = J[md].min(); f = J[m].min()
            diff[ik, iw] = d - f
            doe_best[ik, iw] = d
fig2, axes = plt.subplots(1, 2, figsize=(15, 6))
im0 = axes[0].pcolormesh(Wg, Kg, doe_best, shading='auto', cmap='viridis')
axes[0].set_title('1st-stage (representative) best strided JSD\nachievable at budget (<= wbits, <= eff_kvbits)')
axes[0].set_xlabel('wbits budget'); axes[0].set_ylabel('eff_kvbits budget')
fig2.colorbar(im0, ax=axes[0], label='min JSD')
im1 = axes[1].pcolormesh(Wg, Kg, diff, shading='auto', cmap='inferno')
axes[1].set_title('JSD improvement of 2nd-stage joint search\n(1st_min - 2nd_min);  ~0 = no difference')
axes[1].set_xlabel('wbits budget'); axes[1].set_ylabel('eff_kvbits budget')
fig2.colorbar(im1, ax=axes[1], label='JSD reduction (2nd over 1st)')
# mark the deployable band boundary
for a in axes:
    a.axhline(2.5, color='w', ls='--', lw=1, alpha=.7)
    a.text(2.55, 2.55, 'deployable band (eff_kvbits>=2.5): 2nd ~= 1st', color='w', fontsize=9)
fig2.suptitle('Where does the 2nd-stage joint search actually reduce strided JSD? '
              '(only the aggressive low-KV corner)', fontsize=12)
fig2.tight_layout(rect=[0, 0, 1, 0.96])
out2 = os.path.join(HERE, 'strided_jsd_diff_map.png')
fig2.savefig(out2, dpi=130); print('wrote', out2)

# ---------------- console summary ----------------
print('\n=== summary: min strided JSD (1st representative vs 2nd joint) ===')
print(' (wbits,eff_kvbits) | 1st_min | 2nd_min | reduction | bootstrap p(real)')
for lab, d, f, p in zip(labs, dmins, fmins, ps):
    print(f'   {lab:16s} |  {d:.4f} | {f:.4f} |  {d-f:+.4f}  | {p:.3f} {"REAL" if p>0.95 else ("maybe" if p>0.6 else "tie(noise)")}')
print('\nDeployable band (eff_kvbits>=2.5): median JSD reduction =',
      round(float(np.nanmedian(diff[Kg>=2.5])), 4),
      '| aggressive corner (eff_kvbits<2.0):', round(float(np.nanmedian(diff[Kg<2.0])), 4))
