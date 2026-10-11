"""viz_four_methods_bench.py

Four search variants vs memory budget on four metrics, one panel per
(metric, n_token). Modelled on `joint_search_vs_baseline.py`, but the source
data is read straight from the post_search `results.csv` files instead of an
embedded TSV block.

Series (all four are memory frontiers → drawn as lines, sorted by memory):

  MCKP Search        save/search/mckp/2608030130_*/iter_mckp.stats
  Baseline Search    save/baseline_search/2608030130_*/iter_500.stats
  Second Search AWQ  save/second_search/2608071659_*_joint_awq_*/iter_15.stats
  Second Search HQQ  save/second_search/2608080139_*_joint_hqq_*/iter_200.stats
  HQQ + RULER calib  SAME 2608080139_*_joint_hqq_* pool as the row above, plus
                     a benchmark-calibrated TIE-BREAK: --bench_calib_dir points
                     at a correlation.py 200-arch campaign
                     (save/correlation/2607301912_*, RULER/LongBench-E labels)
                     and re-orders top-1 only among archs that TIE on measured
                     loss inside the budget box. It is not a replacement
                     selection rule. The calib dir is fixed infrastructure
                     (an AWQ sweep, matching --w_method awq that every run here
                     evaluates with), so the pool is what names the series.
                     Budgets and metric protocol match the row above → the pair
                     is a direct A/B on the tie-break alone.

All four were evaluated with the same `--metric_tasks` protocol
(wt2_jsd_pp128_s32 is the search objective), so the rows are directly
comparable. Rows still missing a benchmark (jobs in flight) drop out of that
panel only — the count is reported on stdout.
"""
import os
import csv
import warnings
from collections import namedtuple, defaultdict

import numpy as np
import matplotlib.pyplot as plt

# ─────────────────────── source data ───────────────────────
ROOT = '/home1/leesangjun/out/actquant/post_search'
OUT = ('/home1/leesangjun/SJ/actquant/search/visualize/fig/'
       'four_methods_bench.png')

# label → (results.csv dir, color, marker, linestyle)
# Baseline-style references are dashed; the two second-search runs are solid.
SOURCES = [
    ('Baseline Search',      '260807/baseline_bench',      '#2E9E62', 's', '--'),
    ('MCKP Search',          '260808/mckp_bench',          '#333333', '^', '--'),
    ('Second Search (AWQ)',  '260808/second_awq_bench',    '#2351AB', 'o', '-'),
    ('Second Search (HQQ)',  '260809/second_hqq_bench',    '#C0392B', 'D', '-'),
    # 숨김: 다시 보려면 주석 해제 (다른 계열 색은 고정이라 영향 없음)
    # ('HQQ + RULER calib',  '260818/second_hqq_calib',    '#8E44AD', 'v', '-'),
    ('AWQ + RULER calib',    '260818/second_awq_calib',    '#E67E22', '<', '-'),
]

# Metric rows. `ppl` gives the data-driven limits used for the PPL panels in
# the reference script; `logy` is for metrics whose range is wide enough that a
# linear axis would squash the high-memory end (C4 PPL spans ~12 to ~430 here,
# unlike the 11-25 cluster the reference script was tuned for). `seqlens=None`
# means every column; LongBench-E is reported at 16384 only (its own documents
# are far shorter than the n_token budget, so the other columns just restate it
# under a different KV budget).
Metric = namedtuple('Metric', 'key ylabel ppl logy seqlens')
METRICS = [
    Metric('c4_ppl',             'C4 PPL full-window (↓)',    False, True,  None),
    Metric('wt2_jsd_pp128_s32',  'wt2 JSD pp128 s32 (↓)',     True,  False, None),
    # The only quality metric EVERY series measured — the two calib batches use
    # different --metric_tasks sets, so this is the one comparable JSD row.
    Metric('gov_jsd_pp128_s32',  'gov JSD pp128 s32 (↓)',     True,  False, None),
    # Answer-phase C4 PPL (prefill + last 128 tokens, stride 32) — same forward
    # protocol as the JSD objective. Only the AWQ calib batch measured it.
    Metric('c4_ppl_pp128_s32',   'C4 PPL pp128 s32 (↓)',      True,  False, None),
    Metric('lb_overall_avg',     'LongBench-E Avg. (%) (↑)',  False, False, [16384]),
    Metric('ruler_overall_avg',  'RULER Avg. (↑)',            False, False, None),
]

# Fallback header names (older runs wrote the bracketed `[0] ppl:` list).
ALIASES = {'c4_ppl': ['c4_ppl', 'ppl_c4']}

SEQLENS = [16384, 32768, 65536, 131072]


# ─────────────────────── parsing ───────────────────────
def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float('nan')


def load(csv_dir):
    """results.csv → {n_token: ndarray (N, 1+len(METRICS))}, memory-sorted.

    Column 0 is memory in bytes; columns 1.. follow METRICS order. Cells that
    are blank (benchmark not reached, or the job died) become NaN.
    """
    path = os.path.join(ROOT, csv_dir, 'results.csv')
    with open(path, newline='') as f:
        rows = list(csv.reader(f))
    hdr, body = rows[0], rows[1:]
    ix = {n: i for i, n in enumerate(hdr) if n}

    def col(name):
        for cand in ALIASES.get(name, [name]):
            if cand in ix:
                return ix[cand]
        return None

    mcols = [col(m.key) for m in METRICS]
    by = defaultdict(list)
    for r in body:
        if 'memory' not in ix or 'n_token' not in ix:
            continue
        mem, nt = _num(r[ix['memory']]), _num(r[ix['n_token']])
        if not np.isfinite(mem) or not np.isfinite(nt):
            continue  # arch selection failed (no candidate in the budget box)
        rec = [mem] + [_num(r[c]) if c is not None and c < len(r) else np.nan
                       for c in mcols]
        by[int(nt)].append(rec)
    return {k: np.array(sorted(v, key=lambda t: t[0]), dtype=float)
            for k, v in by.items()}


# ─────────────────────── plotting ───────────────────────
def _xy(arr, mi):
    """(N, 1+M) ndarray → (memory_GB, y) with NaN rows dropped."""
    if arr is None or arr.size == 0:
        return None, None
    y = arr[:, 1 + mi]
    mask = ~np.isnan(y)
    if not mask.any():
        return None, None
    return arr[mask, 0] / 1e9, y[mask]


def draw_panel(ax, metric, mi, seqlen, series):
    ys_all, plotted = [], False
    for label, color, marker, ls, data in series:
        x, y = _xy(data.get(seqlen), mi)
        if x is None:
            continue
        ax.plot(x, y, marker=marker, ls=ls, ms=6, lw=1.8, c=color,
                label=label, zorder=4 if ls == '-' else 3)
        ys_all.append(y)
        plotted = True

    if metric.logy:
        ax.set_yscale('log')
    elif metric.ppl and ys_all:
        # Linear axis with data-driven limits: this metric clusters tightly
        # with a few right-end spikes, so a fixed range wastes the axis.
        ys = np.concatenate(ys_all)
        lo, hi = float(ys.min()), float(ys.max())
        pad = 0.08 * (hi - lo) if hi > lo else max(abs(lo) * 0.1, 1e-6)
        ax.set_ylim(lo - pad, hi + pad)

    ax.set_title(f'{metric.ylabel.split(" (")[0]}  (n_token={seqlen})',
                 fontsize=12)
    ax.set_xlabel('Memory (GB)')
    ax.set_ylabel(metric.ylabel)
    ax.grid(c='0.85', which='both')
    if not plotted:
        ax.text(0.5, 0.5, 'no data yet', transform=ax.transAxes,
                ha='center', va='center', color='0.55', fontsize=13)
    return plotted


def main():
    series = []
    for label, d, color, marker, ls in SOURCES:
        series.append((label, color, marker, ls, load(d)))

    print(f'{"series":22} ' + ' '.join(f'{s:>26}' for s in SEQLENS))
    for label, _, _, _, data in series:
        cells = []
        for sl in SEQLENS:
            arr = data.get(sl)
            if arr is None:
                cells.append('-')
                continue
            n = len(arr)
            got = [int(np.isfinite(arr[:, 1 + i]).sum())
                   for i in range(len(METRICS))]
            cells.append(f'n={n} c4/jsd/lb/ru={"/".join(map(str, got))}')
        print(f'{label:22} ' + ' '.join(f'{c:>26}' for c in cells))

    nrow, ncol = len(METRICS), len(SEQLENS)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.7 * nrow),
                             squeeze=False)
    for r, metric in enumerate(METRICS):
        shown = metric.seqlens or SEQLENS
        for c, sl in enumerate(SEQLENS):
            if sl not in shown:
                axes[r][c].axis('off')
                continue
            draw_panel(axes[r][c], metric, r, sl, series)

    # One shared legend for all 16 panels — a per-panel legend repeated 16
    # times only eats plot area.
    handles = [plt.Line2D([], [], color=c, marker=m, ls=ls, ms=6, lw=1.8,
                          label=lbl)
               for lbl, c, m, ls, _ in series]
    fig.legend(handles=handles, loc='upper center', ncol=len(handles),
               fontsize=12, frameon=False, bbox_to_anchor=(0.5, 0.975))

    fig.suptitle('Llama-3.1-8B-Instruct — MCKP / Baseline / Second Search '
                 '(AWQ, HQQ)   ·   objective: wt2_jsd_pp128_s32',
                 y=1.0, fontsize=15)
    plt.tight_layout(rect=(0, 0, 1, 0.955))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    plt.savefig(OUT, dpi=200, bbox_inches='tight')
    print(f'\nsaved: {OUT}')


if __name__ == '__main__':
    main()
