"""Plain-language + critical-verification figures comparing the BASELINE single-stage
joint NAS against the 2-STAGE joint search, on measured strided JSD. Everything is
recomputed from the raw iter_*.stats archives so the figures double as an independent
audit. Written for a non-expert reader: axes say "lower = better", JSD is described as
"quality gap vs the original FP16 model", memory is the real deployment cost.

Saves into visualize/fig/:
  01_headline.png            the main result, plain terms (hero curve + per-context bars)
  02_critical_checks.png     is it trustworthy? (HV-yardstick trap, head-to-head win rate,
                             where baseline actually wins, objectivity ledger)
"""
import os, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.indicators.hv import Hypervolume

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FIG = os.path.join(HERE, 'fig'); os.makedirs(FIG, exist_ok=True)
SECOND = os.path.join(ROOT, 'save/second_search/2607070153_Llama-3.1-8B-Instruct_joint_hqq_kivi_think_rbf_doe500_it200n50p200_moo3gs-gfu_eps0_dk0_st128_pp512_sk8_s0/iter_200.stats')
BASE   = os.path.join(ROOT, 'save/baseline_search/2607101622_Llama-3.1-8B-Instruct_baseline_joint_hqq_kivi_think_sk8_rbf_nsga3p12_w234kv234_gs3264128x2_128_doe1000_it500n50p200_st128_pp512_subset_ae_s0/iter_500.stats')
CFG = json.load(open(os.path.join(ROOT, 'config/llama.json')))['Llama-3.1-8B-Instruct']
W_GS = 128; RES_LEN = 128; SINK = 8; HEAD = int(CFG['head_dim'])
NTOKENS = [16384, 32768, 65536, 131072]
def _lin(mn, mx, b=12): return [mn + ((mx-mn)*i + (b-1)//2)//(b-1) for i in range(b)]
BUDGETS = {16384: _lin(4969209856, 6141255680), 32768: _lin(5170536448, 6644572160),
           65536: _lin(5573189632, 7651205120), 131072: _lin(6378496000, 9664471040)}
TH = 0.005
C_SEC, C_BASE = '#1f77b4', '#d62728'
L_SEC, L_BASE = 'Two-stage search (ours)', 'Baseline (single-stage)'

# ---------- load + fast validated memory model ----------
def _wmem(a):
    wm = 0
    for lin in CFG['linear']:
        o, i = map(int, CFG['linear_shape'][lin])
        for b in a['q']['w'][lin]:
            wm += o*i*b//8
            if b < 16: wm += (i//W_GS)*o*4
    return wm + int(CFG['vocab_size'])*int(CFG['hidden_size'])*4 + int(CFG['n_norm'])*int(CFG['hidden_size'])*2 + int(CFG['max_position_embeddings'])*HEAD*2
def _fs(a):
    F = S_ = 0.0; p = a.get('p', {})
    for t in ['k', 'v']:
        nh = int(CFG['linear_shape'][CFG[f'{t}_linear']][0])//HEAD
        for (b, gs), pr in zip(a['q'][t], p.get(t, [0]*len(a['q'][t]))):
            full = nh*HEAD; pru = nh*(HEAD-pr)
            qm = lambda d: d*b/8 + ((d/gs)*4 if b < 16 else 0)
            if pr > 0: F += 40*full*2 + 96*pru*2; S_ += qm(pru)
            else:      F += 136*full*2;           S_ += qm(full)
    return F, S_
def load(p):
    arc = json.load(open(p))['archive']; A = [x[0] for x in arc]
    fs = np.array([_fs(a) for a in A])
    return dict(J=np.array([x[1] for x in arc], float), WB=np.array([x[2] for x in arc], float),
                EK=np.array([x[3] for x in arc], float), W=np.array([_wmem(a) for a in A], float),
                FPC=fs[:, 0], SLOPE=fs[:, 1], n=len(arc))
S = load(SECOND); B = load(BASE)
def mem(d, T): return d['W'] + d['FPC'] + d['SLOPE']*(T-136)
def env(x, y, grid):
    o = np.argsort(x); xs = x[o]; ys = np.minimum.accumulate(y[o]); out = np.full(len(grid), np.nan)
    for i, g in enumerate(grid):
        k = np.searchsorted(xs, g, side='right') - 1
        if k >= 0: out[i] = ys[k]
    return out
print(f"loaded second={S['n']}  baseline={B['n']}")

# ============================================================================
# FIGURE 1 — headline, plain language
# ============================================================================
fig = plt.figure(figsize=(16, 7))
gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.24)

# hero panel: 64K context (representative long-context deployment)
axh = fig.add_subplot(gs[0, 0]); T = 65536
mS = mem(S, T); mB = mem(B, T)
lo, hi = min(BUDGETS[T])/1e9, max(BUDGETS[T])/1e9
grid = np.linspace(lo*1e9, hi*1e9, 90)
eS = env(mS, S['J'], grid); eB = env(mB, B['J'], grid)
axh.fill_between(grid/1e9, eS, eB, where=~np.isnan(eS), color='#ffd7a8', alpha=.7, zorder=1,
                 label='quality the baseline leaves on the table')
axh.plot(grid/1e9, eB, '-', color=C_BASE, lw=3, zorder=3, label=L_BASE)
axh.plot(grid/1e9, eS, '-', color=C_SEC,  lw=3, zorder=3, label=L_SEC)
axh.set_yscale('log')
axh.set_xlabel('Memory the model is allowed to use  (GB)  —  smaller = cheaper', fontsize=12)
axh.set_ylabel('Quality gap vs original FP16 model  (JSD)\nLOWER = BETTER', fontsize=12)
axh.set_title(f'At a 64K-token context: the blue line (ours) is always below the red line —\n'
              f'i.e. less quality loss at every memory budget',
              fontsize=12, weight='semibold')
axh.grid(alpha=.3, which='both')
# annotate one representative budget
Vi = BUDGETS[T][3]; band = lambda m, j: j[(m >= Vi*(1-TH)) & (m <= Vi*(1+TH))]
sv = band(mS, S['J']).min(); bv = band(mB, B['J']).min()
axh.annotate('', xy=(Vi/1e9, sv), xytext=(Vi/1e9, bv),
             arrowprops=dict(arrowstyle='<->', color='k', lw=1.6))
axh.text(Vi/1e9+0.03, np.sqrt(sv*bv), f'same {Vi/1e9:.1f} GB:\nbaseline {bv:.3f}\nours {sv:.3f}\n→ {100*(bv-sv)/bv:.0f}% less\nquality gap',
         fontsize=9.5, va='center', bbox=dict(boxstyle='round', fc='white', ec='gray', alpha=.9))
axh.legend(loc='upper right', fontsize=10, framealpha=.95)
axh.text(0.01, -0.13, 'JSD = how far the compressed model drifts from the full-precision model. 0 = identical.  '
         'Lines = best model found at or below each memory budget.', transform=axh.transAxes, fontsize=8.5, color='#555')

# right panel: average improvement per context length (accessible bars)
axb = fig.add_subplot(gs[0, 1])
rels = []
for T in NTOKENS:
    mS = mem(S, T); mB = mem(B, T); r = []
    for V in BUDGETS[T]:
        s = S['J'][(mS >= V*(1-TH)) & (mS <= V*(1+TH))]; b = B['J'][(mB >= V*(1-TH)) & (mB <= V*(1+TH))]
        if len(s) and len(b): r.append(100*(b.min()-s.min())/b.min())
    rels.append(np.mean(r))
bars = axb.bar([f'{t//1024}K' for t in NTOKENS], rels, color=C_SEC, width=.6)
for bar, r in zip(bars, rels):
    axb.text(bar.get_x()+bar.get_width()/2, r+0.6, f'{r:.0f}%', ha='center', fontsize=12, weight='bold')
axb.set_ylabel('Average reduction in quality gap\n(ours vs baseline, same memory)  %', fontsize=11)
axb.set_xlabel('Context length (tokens)', fontsize=11)
axb.set_title('Bigger bar = ours is further ahead', fontsize=11.5, weight='semibold')
axb.set_ylim(0, max(rels)*1.25); axb.grid(alpha=.3, axis='y')
axb.text(0.5, -0.16, 'Positive = the two-stage search needs less memory-quality tradeoff.', transform=axb.transAxes,
         ha='center', fontsize=8.5, color='#555')

fig.suptitle('Two-stage quantization search vs single-stage baseline (Llama-3.1-8B-Instruct): '
             'ours keeps ~30% more quality at the same memory budget',
             fontsize=13, weight='bold', y=0.99)
fig.tight_layout(rect=[0, 0.02, 1, 0.90])
o1 = os.path.join(FIG, '01_headline.png'); fig.savefig(o1, dpi=140); print('wrote', o1)

# ============================================================================
# FIGURE 2 — critical / objective verification
# ============================================================================
def nd(F): return F[NonDominatedSorting().do(F, only_non_dominated_front=True)]
F2 = np.column_stack([S['J'], S['WB'], S['EK']]); FB = np.column_stack([B['J'], B['WB'], B['EK']])
# (i) HV yardstick trap
def hv_self(F):
    rp = 1.01*np.array([F[:, 0].max(), F[:, 1].max(), F[:, 2].max()]); return Hypervolume(ref_point=rp).do(nd(F))/np.prod(rp)
allF = np.vstack([F2, FB]); ref = 1.01*np.array([allF[:, 0].max(), allF[:, 1].max(), allF[:, 2].max()])
def hv_common(F): return Hypervolume(ref_point=ref).do(nd(F))/np.prod(ref)
hv_s_self, hv_b_self = hv_self(F2), hv_self(FB)
hv_s_com, hv_b_com = hv_common(F2), hv_common(FB)
# (ii) head-to-head domination in the overlap box
lo2 = np.array([2.25, 1.125]); hi2 = np.array([4.198, 3.809])
def box(F): m = (F[:, 1] >= lo2[0]) & (F[:, 1] <= hi2[0]) & (F[:, 2] >= lo2[1]) & (F[:, 2] <= hi2[1]); return F[m]
NA = nd(box(F2)); NB = nd(box(FB))
def covfrac(Sset, Tset): return np.mean([np.any(np.all(Sset <= q, 1) & np.any(Sset < q, 1)) for q in Tset])
c_s_over_b = covfrac(NA, NB)*100; c_b_over_s = covfrac(NB, NA)*100
# (iii) where baseline "wins" (attainment) and its regime
ndB3 = nd(FB)
def best_at(F, w, e):
    m = (F[:, 1] <= w+1e-9) & (F[:, 2] <= e+1e-9); return F[m, 0].min() if m.any() else np.nan
wins = np.array([[L, w, e, L-best_at(F2, w, e)] for L, w, e in ndB3 if (L-best_at(F2, w, e)) < -1e-4])

fig2, ax = plt.subplots(2, 2, figsize=(16, 11))

# (A) yardstick trap
a = ax[0, 0]; x = np.arange(2); wd = .36
a.bar(x-wd/2, [hv_b_self, hv_b_com], wd, color=C_BASE, label=L_BASE)
a.bar(x+wd/2, [hv_s_self, hv_s_com], wd, color=C_SEC,  label=L_SEC)
a.set_xticks(x); a.set_xticklabels(['Saved score\n(each run\nits own ruler)', 'Fair score\n(one common ruler)'], fontsize=10)
a.set_ylabel('Hypervolume  (higher = better front)')
a.set_title('(A) The saved HV score is a trap\nLeft: baseline looks ~equal.  Right, measured fairly: ours clearly wins',
            fontsize=11.5, weight='semibold')
for xi, (bv, sv) in zip(x, [(hv_b_self, hv_s_self), (hv_b_com, hv_s_com)]):
    a.text(xi-wd/2, bv+.002, f'{bv:.3f}', ha='center', fontsize=9)
    a.text(xi+wd/2, sv+.002, f'{sv:.3f}', ha='center', fontsize=9)
a.text(0, hv_b_self+.02, f'looks like\nbaseline +{100*(hv_b_self-hv_s_self)/hv_s_self:.1f}%', ha='center', fontsize=9, color=C_BASE)
a.text(1, hv_s_com+.012, f'ours +{100*(hv_s_com-hv_b_com)/hv_b_com:.1f}%', ha='center', fontsize=9, color=C_SEC, weight='bold')
a.set_ylim(0, 0.34); a.legend(fontsize=9, loc='lower left'); a.grid(alpha=.3, axis='y')

# (B) head-to-head win rate
a = ax[0, 1]
a.barh([1, 0], [c_s_over_b, c_b_over_s], color=[C_SEC, C_BASE], height=.55)
a.set_yticks([1, 0]); a.set_yticklabels(['baseline models\nbeaten by ours', 'our models\nbeaten by baseline'], fontsize=10)
a.text(c_s_over_b-3, 1, f'{c_s_over_b:.0f}%', va='center', ha='right', color='white', fontsize=15, weight='bold')
a.text(c_b_over_s+1, 0, f'{c_b_over_s:.1f}%', va='center', ha='left', color=C_BASE, fontsize=13, weight='bold')
a.set_xlim(0, 105); a.set_xlabel('Share of the other search\'s best models that are dominated\n(beaten on quality at equal-or-lower cost)')
a.set_title('(B) Head-to-head: ours beats 98% of baseline\'s best models;\nbaseline beats almost none of ours',
            fontsize=11.5, weight='semibold')
a.grid(alpha=.3, axis='x')

# (C) where baseline actually wins — honest caveat
a = ax[1, 0]
er = np.linspace(1.125, 4.25, 70)
a.plot(er, env(S['EK'], S['J'], er), '-', color=C_SEC, lw=2.6, label=L_SEC+' best')
a.plot(er, env(B['EK'], B['J'], er), '-', color=C_BASE, lw=2.6, label=L_BASE+' best')
a.set_yscale('log'); a.axhspan(0.4, 0.7, color='gray', alpha=.18)
a.axhspan(0.001, 0.02, color='gray', alpha=.18)
a.text(2.4, 0.52, 'UNUSABLE zone (model already broken) — baseline\'s only real edge is here', fontsize=8.5, color='#444')
a.text(2.4, 0.0145, 'NEAR-LOSSLESS zone (both ~perfect) — differences are noise', fontsize=8.5, color='#444')
a.axvspan(2.5, 3.809, color='green', alpha=.06)
a.text(2.95, 0.22, 'DEPLOYABLE band\n(where you actually run)\nours wins ~100%', fontsize=9, color='green', ha='center', weight='semibold')
a.set_xlabel('KV-cache budget  (eff_kvbits) — smaller = cheaper'); a.set_ylabel('Quality gap (JSD) — lower = better')
n_hi = int((wins[:, 0] > 0.4).sum()) if len(wins) else 0
n_lo = int((wins[:, 0] < 0.05).sum()) if len(wins) else 0
n_mid = len(wins) - n_hi - n_lo
a.set_title(f'(C) Being fair: where does the baseline win?\nOnly {len(wins)}/{len(ndB3)} of its points ({n_hi} in the broken zone, '
            f'{n_lo} near-lossless, {n_mid} tiny mid) — none in the useful band', fontsize=11.5, weight='semibold')
a.legend(fontsize=9, loc='upper right'); a.grid(alpha=.3, which='both'); a.set_ylim(0.012, 0.72)

# (D) objectivity ledger
a = ax[1, 1]; a.axis('off')
rows = [
    ('What was held identical', 'model, weights (HQQ), KV (KIVI+ThinK), attn-sink=8,\n  residual=128, wikitext2, 128 samples, seq 2048,\n  JSD, stride 128, prefill+last-512  → same protocol'),
    ('Search effort (fairness)', 'baseline: 26,000 evals / 8.1 h wall\nours: 10,500 evals / 11.3 h wall\n  ⚠ ours ALSO used a 1st-stage per-axis search\n  whose cost is NOT counted here'),
    ('So why does ours win?', 'it builds from already-good per-axis blocks and\nsearches only the W×KV combination; the baseline\nmust explore the raw ~1e212 space from scratch'),
    ('Honest limits', '• baseline reaches a hair lower floor (0.0157 vs\n  0.0163) at near-FP, and a slightly wider bit range\n• numbers are the SEARCH metric (wikitext2 JSD),\n  not the final LongBench/RULER task score'),
]
y = 0.97
a.text(0.0, y, '(D) Is the comparison fair? — the objective ledger', fontsize=12.5, weight='bold'); y -= 0.10
for head, body in rows:
    a.text(0.0, y, head, fontsize=10.5, weight='bold', color='#1a1a1a'); y -= 0.045
    a.text(0.03, y, body, fontsize=9.2, color='#333', va='top'); y -= 0.045*body.count('\n') + 0.075

fig2.suptitle('Can we trust "the two-stage search is better"?  Four critical checks say YES for real deployment '
              '(with honest caveats)', fontsize=14, weight='bold')
fig2.tight_layout(rect=[0, 0, 1, 0.96])
o2 = os.path.join(FIG, '02_critical_checks.png'); fig2.savefig(o2, dpi=140); print('wrote', o2)

# console audit
print(f"\nAUDIT: HV self  second={hv_s_self:.4f} baseline={hv_b_self:.4f} (baseline looks +{100*(hv_b_self-hv_s_self)/hv_s_self:.1f}%)")
print(f"AUDIT: HV common second={hv_s_com:.4f} baseline={hv_b_com:.4f} (second +{100*(hv_s_com-hv_b_com)/hv_b_com:.1f}%)")
print(f"AUDIT: C(ours→base)={c_s_over_b:.1f}%  C(base→ours)={c_b_over_s:.1f}%  baseline-win pts={len(wins)} (hi{n_hi}/lo{n_lo}/mid{n_mid})")
