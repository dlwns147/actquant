"""Calibration-proxy  ↔  LongBench-E / RULER correlation visualisation.

Question: how well do the current top calibration proxies
    * gov_jsd_pp128_s32    (gov_report 8K, prefill_prompt, last128, stride32)
    * needle_jsd_pp128_s32 (synthetic NIAH, prefill_prompt, last128, stride32)
    * wt2_ppl_pp128_s32    (wikitext2 2K answer-phase PPL)
predict the expensive downstream long-context benchmarks LongBench-E and RULER?

Data source — the correlation.py result_<idx>.json dumps of the n200 QS run
that measured BOTH the proxies AND the benchmarks with the updated RULER /
LongBench code (attn_sink=8, n_token=16384):
    * 2607301912 ... n200
Safe to re-run mid-sweep: archs whose benchmarks are still pending are skipped
per-panel (N is annotated everywhere).

LongBench-E stores per-task scores as {'0-4k':…, '4-8k':…, '8k+':…} buckets;
we use the bucket mean as the task score (task-level view; the bucket-level
correlation split is in the aggregate CSVs).

JSD/PPL is lower=better, benchmark score is higher=better ⇒ a GOOD proxy shows
a strong NEGATIVE correlation.  We report signed Pearson r and Spearman rho
(tie-averaged ranks — RULER has ceiling ties).

Outputs (this dir):
    proxy_vs_benchmark_scatter.png       3 proxies x {LongBench-E, RULER} scatter grid
    proxy_vs_benchmark_corrbar.png       |r| / |rho| summary bars
    proxy_vs_benchmark_task_heatmap.png  Spearman rho per individual task
    ruler_task_scatter.png               per-task scatter vs primary proxy (13 panels)
    longbench_e_task_scatter.png         per-task scatter vs primary proxy (13 panels)
"""
import os, json, glob
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
CORR = os.path.join(ROOT, 'save', 'correlation')

# ── dataset that carries both proxies and benchmark scores (same protocol) ──
DIRS = [
    ('n200', '2607301912_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_'
             'g128r128_sk8_t16384_n200_s0_qs_metric_w01599_metric_eff_kv01599_r'),
]
SRC_COLOR = {'n200': '#1f77b4'}

PROXIES = [
    ('gov_jsd_pp128_s32',    'gov_jsd_pp128_s32\n(gov 8K, prefill, last128 s32)'),
    ('needle_jsd_pp128_s32', 'needle_jsd_pp128_s32\n(NIAH, prefill, last128 s32)'),
    ('wt2_ppl_pp128_s32',    'wt2_ppl_pp128_s32\n(wt2 2K, prefill, last128 s32)'),
]
PRIMARY = 'gov_jsd_pp128_s32'         # per-task scatter figures use this one

LB_TASKS = ['qasper', 'multifieldqa_en', 'hotpotqa', '2wikimqa', 'gov_report',
            'multi_news', 'trec', 'triviaqa', 'samsum', 'passage_count',
            'passage_retrieval_en', 'lcc', 'repobench-p']
RULER_TASKS = ['niah_single_1', 'niah_single_2', 'niah_single_3',
               'niah_multikey_1', 'niah_multikey_2', 'niah_multikey_3',
               'niah_multivalue', 'niah_multiquery', 'ruler_vt',
               'ruler_cwe', 'ruler_fwe', 'ruler_qa_squad', 'ruler_qa_hotpot']


def _task_score(v):
    """LongBench-E task value: {'0-4k':…} bucket dict → bucket mean; RULER
    task value: plain float. NaN when missing/non-numeric."""
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, dict):
        vals = [x for x in v.values() if isinstance(x, (int, float))]
        if vals:
            return float(np.mean(vals))
    return np.nan


def _bench_avg(d, tasks):
    """Mean over `tasks` iff every task is present & numeric, else NaN."""
    if not isinstance(d, dict):
        return np.nan
    vals = [_task_score(d.get(t)) for t in tasks]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if len(vals) == len(tasks) else np.nan


def load_rows():
    rows = []
    for src, name in DIRS:
        d = os.path.join(CORR, name)
        for f in sorted(glob.glob(os.path.join(d, 'result_*.json')),
                        key=lambda p: int(p.split('_')[-1].split('.')[0])):
            r = json.load(open(f))
            row = {'src': src, 'idx': r.get('idx')}
            comp = r.get('complexity') or {}
            for ck in ('wbits', 'eff_kvbits', 'memory'):
                try:
                    row[ck] = float(comp.get(ck))
                except (TypeError, ValueError):
                    row[ck] = np.nan
            for pk, _ in PROXIES:
                v = r.get(pk)
                row[pk] = float(v) if isinstance(v, (int, float)) else np.nan
            lb, ru = r.get('longbench_e'), r.get('ruler')
            row['LongBench-E'] = _bench_avg(lb, LB_TASKS)
            row['RULER'] = _bench_avg(ru, RULER_TASKS)
            for t in LB_TASKS:
                row['lb__' + t] = _task_score(lb.get(t)) if isinstance(lb, dict) else np.nan
            for t in RULER_TASKS:
                row['ru__' + t] = _task_score(ru.get(t)) if isinstance(ru, dict) else np.nan
            rows.append(row)
    return rows


def _pearson(x, y):
    if len(x) < 3:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _rank(x):
    """Tie-averaged ranks (RULER ceiling ties would bias argsort ranks)."""
    order = np.argsort(x, kind='mergesort')
    ranks = np.empty(len(x), float)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def _spearman(x, y):
    if len(x) < 3:
        return np.nan
    return float(np.corrcoef(_rank(np.asarray(x)), _rank(np.asarray(y)))[0, 1])


def _clean(rows, xk, yk, extra=()):
    x = np.array([r[xk] for r in rows], float)
    y = np.array([r[yk] for r in rows], float)
    s = np.array([r['src'] for r in rows])
    m = ~np.isnan(x) & ~np.isnan(y)
    ex = [np.array([r[k] for r in rows], float)[m] for k in extra]
    return (x[m], y[m], s[m]) + tuple(ex)


# ════════════════════════════════════════════════════════════════════════════
rows = load_rows()
BENCHES = [('LongBench-E', f'LongBench-E avg ({len(LB_TASKS)} tasks, bucket-mean)'),
           ('RULER',       f'RULER avg ({len(RULER_TASKS)} tasks)')]

# ── Figure 1 : scatter grid (3 proxies x 2 benchmarks) ──────────────────────
fig, axes = plt.subplots(len(PROXIES), len(BENCHES),
                         figsize=(12, 14))
for i, (pk, plabel) in enumerate(PROXIES):
    for j, (bk, blabel) in enumerate(BENCHES):
        ax = axes[i, j]
        x, y, s = _clean(rows, pk, bk)
        for src in SRC_COLOR:
            mm = s == src
            ax.scatter(x[mm], y[mm], s=26, alpha=.75,
                       c=SRC_COLOR[src], edgecolors='none',
                       label=f'{src} (N={mm.sum()})')
        pr, sr = _pearson(x, y), _spearman(x, y)
        if len(x) >= 2:                       # OLS trend line
            a, b = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(xs, a * xs + b, 'k--', lw=1.2, alpha=.8)
        ax.set_title(f'Pearson r = {pr:+.3f}   Spearman rho = {sr:+.3f}   (N={len(x)})',
                     fontsize=10)
        if i == len(PROXIES) - 1:
            ax.set_xlabel(pk + '  (lower = better)', fontsize=9)
        if j == 0:
            ax.set_ylabel(plabel + '\n\n' + blabel, fontsize=9)
        else:
            ax.set_ylabel(blabel, fontsize=9)
        ax.grid(alpha=.3); ax.legend(fontsize=7, loc='upper right')
fig.suptitle('Calibration proxy  vs  LongBench-E / RULER  '
             '— Llama-3.1-8B-Instruct, 16 384 tok, sink8 (2607301912 n200)\n'
             'proxy lower = better, benchmark higher = better  ⇒  strong proxy = strong NEGATIVE slope',
             fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.96])
o1 = os.path.join(HERE, 'proxy_vs_benchmark_scatter.png')
fig.savefig(o1, dpi=130); plt.close(fig); print('wrote', o1)

# ── Figure 2 : |correlation| summary bars ───────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
short = [p[0] for p in PROXIES]
for j, (bk, blabel) in enumerate(BENCHES):
    ax = axes[j]
    pears, spear, ns = [], [], []
    for pk, _ in PROXIES:
        x, y, _s = _clean(rows, pk, bk)
        pears.append(abs(_pearson(x, y))); spear.append(abs(_spearman(x, y)))
        ns.append(len(x))
    xpos = np.arange(len(PROXIES))
    b1 = ax.bar(xpos - 0.2, pears, 0.4, color='#4c72b0', label='|Pearson r|')
    b2 = ax.bar(xpos + 0.2, spear, 0.4, color='#dd8452', label='|Spearman rho|')
    for rect, v in zip(b1, pears):
        ax.text(rect.get_x() + rect.get_width() / 2, v + .01, f'{v:.3f}',
                ha='center', va='bottom', fontsize=8)
    for rect, v in zip(b2, spear):
        ax.text(rect.get_x() + rect.get_width() / 2, v + .01, f'{v:.3f}',
                ha='center', va='bottom', fontsize=8)
    ax.set_xticks(xpos)
    ax.set_xticklabels([f'{s}\n(N={n})' for s, n in zip(short, ns)], fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel('|correlation| (higher = better proxy)')
    ax.set_title(blabel); ax.grid(alpha=.3, axis='y'); ax.legend(fontsize=9)
fig.suptitle('Which proxy best predicts the benchmark?  '
             '(|correlation| of proxy vs benchmark avg, 2607301912 n200)', fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
o2 = os.path.join(HERE, 'proxy_vs_benchmark_corrbar.png')
fig.savefig(o2, dpi=130); plt.close(fig); print('wrote', o2)

# ── Figure 3 : per-task Spearman heatmap ────────────────────────────────────
col_keys, col_labels = [], []
for t in LB_TASKS:
    col_keys.append('lb__' + t); col_labels.append('LBE:' + t)
col_keys.append('LongBench-E'); col_labels.append('LBE:AVG')
for t in RULER_TASKS:
    col_keys.append('ru__' + t); col_labels.append('RU:' + t.replace('niah_', 'n_'))
col_keys.append('RULER'); col_labels.append('RU:AVG')

M = np.full((len(PROXIES), len(col_keys)), np.nan)
Nmat = np.zeros_like(M, int)
for i, (pk, _) in enumerate(PROXIES):
    for jc, ck in enumerate(col_keys):
        x, y, _s = _clean(rows, pk, ck)
        M[i, jc] = _spearman(x, y); Nmat[i, jc] = len(x)

fig, ax = plt.subplots(figsize=(0.5 * len(col_keys) + 4, 4.6))
im = ax.imshow(M, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
ax.set_xticks(range(len(col_keys)))
ax.set_xticklabels(col_labels, rotation=60, ha='right', fontsize=8)
ax.set_yticks(range(len(PROXIES)))
ax.set_yticklabels([p[0] for p in PROXIES], fontsize=9)
for i in range(len(PROXIES)):
    for jc in range(len(col_keys)):
        if not np.isnan(M[i, jc]):
            ax.text(jc, i, f'{M[i, jc]:+.2f}', ha='center', va='center',
                    fontsize=6.5,
                    color='white' if abs(M[i, jc]) > 0.6 else 'black')
# separators between LBE block | LBE avg | RULER block | RULER avg
for xb in (len(LB_TASKS) - 0.5, len(LB_TASKS) + 0.5,
           len(col_keys) - 1.5):
    ax.axvline(xb, color='k', lw=1)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
cb.set_label('Spearman rho  (negative = proxy tracks benchmark)')
ax.set_title('Per-task rank correlation:  calibration proxy  vs  each LongBench-E / RULER task\n'
             '(2607301912 n200, Llama-3.1-8B-Instruct 16 384 tok sink8; proxy↓ better ⇒ blue = good)',
             fontsize=11)
fig.tight_layout()
o3 = os.path.join(HERE, 'proxy_vs_benchmark_task_heatmap.png')
fig.savefig(o3, dpi=130); plt.close(fig); print('wrote', o3)

# ── Figures 4/5 : per-task scatter vs the primary proxy ─────────────────────
# One panel per task, x = PRIMARY proxy, y = task score, colored by eff_kvbits
# (KV-axis budget) so KV-driven tasks show a vertical color gradient at fixed x.
# The benchmark AVG panels (highlighted background) sit after the task panels;
# RULER additionally shows the cleaned 10-task avg (ceiling tasks single_1/2/3
# excluded — see the exclusion analysis).
RULER_EXCL = {'niah_single_1', 'niah_single_2', 'niah_single_3'}
for r in rows:
    vals = [r['ru__' + t] for t in RULER_TASKS if t not in RULER_EXCL]
    r['RULER_clean10'] = float(np.mean(vals)) if not np.any(np.isnan(vals)) else np.nan

for bench_name, tasks, prefix, avg_panels, fname in (
        ('RULER', RULER_TASKS, 'ru__',
         [('AVG (13 tasks)', 'RULER'),
          ('AVG clean (10 tasks, -single_1/2/3)', 'RULER_clean10')],
         'ruler_task_scatter.png'),
        ('LongBench-E', LB_TASKS, 'lb__',
         [('AVG (13 tasks, bucket-mean)', 'LongBench-E')],
         'longbench_e_task_scatter.png')):
    panels = [(t, prefix + t, False) for t in tasks] \
           + [(lbl, key, True) for lbl, key in avg_panels]
    ncol = 4
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow))
    axes = np.atleast_2d(axes)
    sc = None
    for k, (label, key, is_avg) in enumerate(panels):
        ax = axes[k // ncol, k % ncol]
        x, y, _s, kv = _clean(rows, PRIMARY, key, extra=('eff_kvbits',))
        sc = ax.scatter(x, y, s=22, c=kv, cmap='viridis', alpha=.8,
                        edgecolors='none')
        pr, sr = _pearson(x, y), _spearman(x, y)
        if len(x) >= 2:
            a, b = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(xs, a * xs + b, 'k--', lw=1.1, alpha=.7)
        ax.set_title(f'{label}\nr={pr:+.3f}  rho={sr:+.3f}  (N={len(x)})',
                     fontsize=9, fontweight='bold' if is_avg else 'normal')
        if is_avg:
            ax.set_facecolor('#fff3da')
            for sp in ax.spines.values():
                sp.set_linewidth(1.8)
        ax.grid(alpha=.3)
        if k // ncol == nrow - 1:
            ax.set_xlabel(PRIMARY, fontsize=8)
        if k % ncol == 0:
            ax.set_ylabel('score', fontsize=8)
    for k in range(len(panels), nrow * ncol):
        axes[k // ncol, k % ncol].axis('off')
    if sc is not None:
        cb = fig.colorbar(sc, ax=axes, fraction=0.015, pad=0.01)
        cb.set_label('eff_kvbits (KV-axis budget)')
    fig.suptitle(f'{bench_name}: per-task score  vs  {PRIMARY}  '
                 f'(2607301912 n200, 16 384 tok sink8)\n'
                 'proxy lower = better; color = eff_kvbits — a color gradient at fixed x ⇒ KV-driven task',
                 fontsize=12)
    o = os.path.join(HERE, fname)
    fig.savefig(o, dpi=130); plt.close(fig); print('wrote', o)

# ── Figure 6 : benchmark vs complexity axes (wbits / eff_kvbits) ────────────
# Which axis drives each benchmark?  Scatters annotate the raw AND partial
# Spearman (other axis rank-partialled out — the QS design samples the axes
# near-independently, so raw ≈ partial).  The right column bins the joint
# (wbits, eff_kvbits) plane: near-vertical iso-score contours = W-driven,
# diagonal contours = both axes matter.
def _partial_spearman(x, y, z):
    rxy, rxz, ryz = _spearman(x, y), _spearman(x, z), _spearman(y, z)
    den = math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    return (rxy - rxz * ryz) / den if den > 0 else np.nan

import math
AXES_BENCHES = [('LongBench-E', 'LongBench-E avg'),
                ('RULER_clean10', 'RULER clean avg (10 tasks)')]
fig, axes = plt.subplots(len(AXES_BENCHES), 3, figsize=(15.5, 4.6 * len(AXES_BENCHES)))
for i, (bk, blabel) in enumerate(AXES_BENCHES):
    for j, (ak, ck, alabel) in enumerate((('wbits', 'eff_kvbits', 'wbits (W-axis)'),
                                          ('eff_kvbits', 'wbits', 'eff_kvbits (KV-axis)'))):
        ax = axes[i, j]
        x, y, _s, c = _clean(rows, ak, bk, extra=(ck,))
        sc = ax.scatter(x, y, s=24, c=c, cmap='viridis', alpha=.8, edgecolors='none')
        sr = _spearman(x, y)
        pr = _partial_spearman(list(x), list(y), list(c))
        ax.set_title(f'{blabel}  vs  {alabel}\n'
                     f'Spearman rho = {sr:+.3f}   partial rho (| other axis) = {pr:+.3f}   (N={len(x)})',
                     fontsize=10)
        ax.set_xlabel(alabel, fontsize=9); ax.grid(alpha=.3)
        if j == 0:
            ax.set_ylabel(blabel, fontsize=10)
        cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label(ck, fontsize=8)
    # joint heatmap
    ax = axes[i, 2]
    x, y, _s, c = _clean(rows, 'wbits', bk, extra=('eff_kvbits',))
    NB = 6
    xe = np.linspace(x.min(), x.max() + 1e-9, NB + 1)
    ye = np.linspace(c.min(), c.max() + 1e-9, NB + 1)
    H = np.full((NB, NB), np.nan)
    for bi in range(NB):
        for bj in range(NB):
            m = (x >= xe[bj]) & (x < xe[bj + 1]) & (c >= ye[bi]) & (c < ye[bi + 1])
            if m.sum():
                H[bi, bj] = y[m].mean()
    im = ax.imshow(H, origin='lower', aspect='auto', cmap='RdYlGn',
                   extent=[xe[0], xe[-1], ye[0], ye[-1]])
    for bi in range(NB):
        for bj in range(NB):
            if not np.isnan(H[bi, bj]):
                ax.text((xe[bj] + xe[bj + 1]) / 2, (ye[bi] + ye[bi + 1]) / 2,
                        f'{H[bi, bj]:.2f}' if H.max() <= 1.5 else f'{H[bi, bj]:.0f}',
                        ha='center', va='center', fontsize=7)
    ax.set_xlabel('wbits', fontsize=9); ax.set_ylabel('eff_kvbits', fontsize=9)
    ax.set_title(f'{blabel} — mean score per (wbits, eff_kvbits) bin\n'
                 'vertical contours = W-driven, diagonal = both axes', fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label('mean score', fontsize=8)
fig.suptitle('Benchmark sensitivity to the two search axes  (2607301912 n200, 16 384 tok sink8)',
             fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
o6 = os.path.join(HERE, 'benchmark_vs_axes.png')
fig.savefig(o6, dpi=130); plt.close(fig); print('wrote', o6)

# ── Figure 7 : corrected-score scatter (post_search top-1 information only) ──
# How much does correcting the gov_jsd score with the FREE complexity
# coordinates (eff_kvbits / wbits — no extra measurement needed at post_search
# time) tighten the benchmark prediction?  Honest evaluation: leave-band-out
# OOF regression (sliding memory bands, K=10 step 5), predicted vs actual.
CORR_FEATS = [
    ('gov_jsd only',        lambda r: [r[PRIMARY], r[PRIMARY] ** 2]),
    ('+ eff_kvbits',        lambda r: [r[PRIMARY], r[PRIMARY] ** 2, r['eff_kvbits']]),
    ('+ eff_kvbits + wbits', lambda r: [r[PRIMARY], r[PRIMARY] ** 2, r['eff_kvbits'], r['wbits']]),
]
fig, axes = plt.subplots(len(AXES_BENCHES), len(CORR_FEATS),
                         figsize=(4.9 * len(CORR_FEATS), 4.4 * len(AXES_BENCHES)))
for i, (bk, blabel) in enumerate(AXES_BENCHES):
    sel = [r for r in rows
           if not any(np.isnan(np.asarray([r[bk] if r[bk] is not None else np.nan,
                                           r[PRIMARY], r['eff_kvbits'],
                                           r['wbits'], r['memory']], float)))]
    sel.sort(key=lambda r: r['memory'])
    ns = len(sel)
    bands = [list(range(s, min(s + 10, ns))) for s in range(0, ns - 9, 5)]
    Yb = np.array([r[bk] for r in sel], float)
    kvc = np.array([r['eff_kvbits'] for r in sel], float)
    for j, (flabel, feat) in enumerate(CORR_FEATS):
        Xb = np.array([[1.0] + feat(r) for r in sel], float)
        oof = np.full(ns, np.nan)
        for band in bands:
            m = np.ones(ns, bool); m[band] = False
            beta, *_ = np.linalg.lstsq(Xb[m], Yb[m], rcond=None)
            oof[band] = Xb[band] @ beta
        cov = ~np.isnan(oof)
        ax = axes[i, j]
        sc = ax.scatter(oof[cov], Yb[cov], s=24, c=kvc[cov], cmap='viridis',
                        alpha=.8, edgecolors='none')
        lo, hi = min(oof[cov].min(), Yb[cov].min()), max(oof[cov].max(), Yb[cov].max())
        ax.plot([lo, hi], [lo, hi], 'k--', lw=1.1, alpha=.7)
        pr = _pearson(oof[cov], Yb[cov]); sr = _spearman(oof[cov], Yb[cov])
        rmse = float(np.sqrt(np.mean((oof[cov] - Yb[cov]) ** 2)))
        ax.set_title(f'{flabel}\nOOF rho = {sr:+.3f}   r = {pr:+.3f}   RMSE = {rmse:.3f}',
                     fontsize=10)
        ax.set_xlabel('predicted (leave-band-out)', fontsize=9)
        if j == 0:
            ax.set_ylabel(f'{blabel}\nactual', fontsize=10)
        ax.grid(alpha=.3)
        cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label('eff_kvbits', fontsize=8)
fig.suptitle('Correcting gov_jsd with post_search-free complexity coordinates '
             '(2607301912 n200, 16 384 tok sink8)\n'
             'leave-band-out OOF predictions vs measured benchmark — color: residual KV '
             'gradient should collapse once eff_kvbits is added',
             fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.93])
o7 = os.path.join(HERE, 'corrected_scatter.png')
fig.savefig(o7, dpi=130); plt.close(fig); print('wrote', o7)

# ── Figure 8 : predictor comparison for the benchmark-target selector ───────
# Same leave-band-out OOF protocol, target = RULER clean avg. Compares the
# OLS-quad correction against the repo predictor families (ard_gp ≈ sklearn GP
# it was ported from; rbf ≈ pySOT-style near-interpolant, scipy equivalent)
# on [gov, eff_kvbits] features and on the raw 416-d arch genome.
# Benchmark labels are NOISY (se~0.017) — the near-interpolating RBF memorises
# that noise; the GP absorbs it in the White term.
try:
    import csv as _csv, json as _json, warnings as _warnings
    _warnings.filterwarnings('ignore')
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
    from scipy.interpolate import RBFInterpolator

    _adir = os.path.join(CORR, DIRS[0][1])
    with open(os.path.join(_adir, 'archs.csv')) as f:
        _arows = {r['idx']: r for r in _csv.DictReader(f)}

    def _genome(idx):
        a = _json.loads(_arows[str(idx)]['arch_json'])
        g = []
        for lin in ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj',
                    'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'):
            g += a['q']['w'][lin]
        for kk in ('k', 'v'):
            g += [b for b, _ in a['q'][kk]] + [gs for _, gs in a['q'][kk]]
        g += a['p']['k'] + a['p']['v']
        return g

    sel = [r for r in rows if not np.isnan(np.asarray(
        [r['RULER_clean10'], r[PRIMARY], r['eff_kvbits'], r['memory']], float)).any()
        and str(r['idx']) in _arows]
    sel.sort(key=lambda r: r['memory'])
    ns = len(sel)
    bands = [list(range(s, min(s + 10, ns))) for s in range(0, ns - 9, 5)]
    Yb = np.array([r['RULER_clean10'] for r in sel], float)
    kvc = np.array([r['eff_kvbits'] for r in sel], float)
    F2 = np.array([[r[PRIMARY], r['eff_kvbits']] for r in sel], float)
    Q = np.array([[1, r[PRIMARY], r[PRIMARY] ** 2, r['eff_kvbits']] for r in sel], float)
    G = np.array([_genome(r['idx']) for r in sel], float)
    G = (G - G.mean(0)) / (G.std(0) + 1e-9)

    def _gp_kernel(d):
        return (ConstantKernel(1, (1e-4, 1e2))
                * Matern(length_scale=np.ones(d) if d <= 2 else 1.0, nu=1.5,
                         length_scale_bounds=(1e-2, 1e4))
                + WhiteKernel(1e-3, (1e-9, 1e-1)))

    def _fit(kind, X, m, b):
        if kind == 'ols':
            beta, *_ = np.linalg.lstsq(X[m], Yb[m], rcond=None)
            return X[b] @ beta
        if kind == 'gp':
            gp = GaussianProcessRegressor(kernel=_gp_kernel(X.shape[1]),
                                          normalize_y=True,
                                          n_restarts_optimizer=2).fit(X[m], Yb[m])
            return gp.predict(X[b])
        lo, hi = X[m].min(0), X[m].max(0)
        U = (X - lo) / (hi - lo + 1e-12)
        sm = 1e-6 if kind == 'rbf' else 1e-2
        return RBFInterpolator(U[m], Yb[m], kernel='cubic', smoothing=sm)(U[b])

    MODELS = [
        ('OLS quad [gov,effkv]',        'ols',  Q),
        ('ard_gp m32 [gov,effkv]',      'gp',   F2),
        ('rbf cubic eta1e-6 [gov,effkv]', 'rbf', F2),
        ('rbf cubic smoothed 1e-2',     'rbfs', F2),
        ('ard_gp m32 genome (416d)',    'gp',   G),
    ]
    stats = []
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))
    for k, (mlabel, kind, X) in enumerate(MODELS):
        oof = np.full(ns, np.nan)
        for band in bands:
            m = np.ones(ns, bool); m[band] = False
            oof[band] = _fit(kind, X, m, band)
        cov = ~np.isnan(oof)
        sr = _spearman(oof[cov], Yb[cov])
        rmse = float(np.sqrt(np.mean((oof[cov] - Yb[cov]) ** 2)))
        regs = np.array([max(Yb[b]) - Yb[max(b, key=lambda i: oof[i])] for b in bands])
        stats.append((mlabel, sr, rmse, regs.mean(), regs.max()))
        ax = axes[k // 3, k % 3]
        sc = ax.scatter(oof[cov], Yb[cov], s=24, c=kvc[cov], cmap='viridis',
                        alpha=.8, edgecolors='none')
        lo, hi = Yb[cov].min(), Yb[cov].max()
        ax.plot([lo, hi], [lo, hi], 'k--', lw=1.1, alpha=.7)
        ax.set_title(f'{mlabel}\nOOF rho = {sr:+.3f}   RMSE = {rmse:.3f}   '
                     f'regret {regs.mean():.3f}/{regs.max():.3f}', fontsize=10)
        ax.set_xlabel('predicted (leave-band-out)', fontsize=9)
        ax.set_ylabel('RULER clean avg (actual)', fontsize=9)
        ax.grid(alpha=.3)
        cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label('eff_kvbits', fontsize=8)
    ax = axes[1, 2]
    xpos = np.arange(len(stats))
    b1 = ax.bar(xpos - 0.2, [s[2] for s in stats], 0.4, color='#4c72b0', label='OOF RMSE')
    b2 = ax.bar(xpos + 0.2, [s[4] for s in stats], 0.4, color='#c44e52', label='band top-1 regret (max)')
    ax.axhline(0.026, color='k', ls=':', lw=1.2,
               label="benchmark noise floor (winner's curse ~0.026)")
    for rect, v in [(r, s[2]) for r, s in zip(b1, stats)] + [(r, s[4]) for r, s in zip(b2, stats)]:
        ax.text(rect.get_x() + rect.get_width() / 2, v + .002, f'{v:.3f}',
                ha='center', va='bottom', fontsize=7)
    ax.set_xticks(xpos)
    ax.set_xticklabels([s[0].replace(' [', '\n[').replace(' (', '\n(') for s in stats], fontsize=7)
    ax.set_ylabel('lower = better'); ax.grid(alpha=.3, axis='y'); ax.legend(fontsize=8)
    ax.set_title('predictor summary (RULER clean avg target)', fontsize=10)
    fig.suptitle('Which predictor for the benchmark-target top-1 selector?  '
                 f'(leave-band-out OOF, N={ns}, 2607301912)\n'
                 'noisy benchmark labels: near-interpolating RBF memorises noise; '
                 'GP absorbs it (White kernel); genome GP reaches the noise floor',
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    o8 = os.path.join(HERE, 'predictor_comparison.png')
    fig.savefig(o8, dpi=130); plt.close(fig); print('wrote', o8)
except ImportError as e:
    print(f'[fig8 skipped] sklearn/scipy unavailable: {e}')

# ── text summary ────────────────────────────────────────────────────────────
print('\n=== proxy vs benchmark-avg correlation (2607301912 n200) ===')
print(f'{"proxy":22s} {"benchmark":12s} {"N":>4s} {"Pearson":>9s} {"Spearman":>9s}')
for pk, _ in PROXIES:
    for bk, _ in BENCHES:
        x, y, _s = _clean(rows, pk, bk)
        print(f'{pk:22s} {bk:12s} {len(x):4d} {_pearson(x, y):+9.3f} {_spearman(x, y):+9.3f}')
