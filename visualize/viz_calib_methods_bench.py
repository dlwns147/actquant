"""viz_calib_methods_bench.py

Four search methods compared under ONE identical post-search configuration:
every series here ran with the benchmark-calibrated tie-break ON
(`--bench_calib_target ruler`) and the same `--metric_tasks` set, so this is
the first apples-to-apples method comparison — earlier figures mixed runs whose
metric protocol had drifted between batches.

  Baseline Search      save/baseline_search/2608030130_*/iter_500.stats
  MCKP Search          save/search/mckp/2608030130_*/iter_mckp.stats
  Second Search AWQ    save/second_search/2608071659_*_joint_awq_*/iter_15.stats
  Second Search HQQ    save/second_search/2608120307_*_joint_hqq_*/iter_200.stats
                       (the rbf-tps / doe500 run — NOT the 2608080139 archive
                       used by 260818/second_hqq_calib)

Grid: 10 memory budgets × 4 n_token per series, one panel per (metric, n_token).
C4 PPL here is the ANSWER-PHASE 8192-window variant (`c4_ppl_sl8192_pp128_s32`,
prefill + last 128 tokens, stride 32) — the same forward protocol as the JSD
objective, so it no longer carries the full-window measurement's spikes.
"""
import os
import csv
from collections import namedtuple, defaultdict

import numpy as np
import matplotlib.pyplot as plt

ROOT = '/home1/leesangjun/out/actquant/post_search'
OUT = ('/home1/leesangjun/SJ/actquant/search/visualize/fig/'
       'calib_methods_bench.png')

# label → (results.csv dir, color, marker, linestyle). Colours match
# viz_four_methods_bench.py so the two figures can be read side by side.
SOURCES = [
    ('Baseline Search',      '260820/baseline_calib',        '#2E9E62', 's', '--'),
    ('MCKP Search',          '260820/mckp_calib',            '#333333', '^', '--'),
    ('Second Search (AWQ)',  '260819/second_awq_calib',      '#2351AB', 'o', '-'),
    ('Second Search (HQQ)',  '260819/second_hqq0812_calib',  '#C0392B', 'D', '-'),
]

# `ppl` = data-driven linear limits; `logy` = log axis (unused here — the
# answer-phase PPLs span a narrow range). `seqlens=None` → every column;
# LongBench-E is reported at 16384 only.
Metric = namedtuple('Metric', 'key ylabel ppl logy seqlens')
METRICS = [
    Metric('c4_ppl_sl8192_pp128_s32', 'C4 PPL sl8192 pp128 s32 (↓)', True, False, None),
    Metric('wt2_jsd_pp128_s32',       'wt2 JSD pp128 s32 (↓)',       True, False, None),
    Metric('lb_overall_avg',          'LongBench-E Avg. (%) (↑)',   False, False, [16384]),
    Metric('ruler_overall_avg',       'RULER Avg. (↑)',             False, False, None),
]
# Also present in every results.csv if you want more rows:
#   gov_jsd_pp128_s32, wt2_jsd_pp512_s32, wt2_ppl_sl8192_pp128_s32, gov_ppl_pp128_s32

SEQLENS = [16384, 32768, 65536, 131072]


def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float('nan')


def load(csv_dir):
    """results.csv → {n_token: ndarray (N, 1+len(METRICS))}, memory-sorted."""
    with open(os.path.join(ROOT, csv_dir, 'results.csv'), newline='') as f:
        rows = list(csv.reader(f))
    hdr, body = rows[0], rows[1:]
    ix = {n: i for i, n in enumerate(hdr) if n}
    mcols = [ix.get(m.key) for m in METRICS]
    by = defaultdict(list)
    for r in body:
        mem, nt = _num(r[ix['memory']]), _num(r[ix['n_token']])
        if not np.isfinite(mem) or not np.isfinite(nt):
            continue  # arch selection failed (no candidate in the budget box)
        by[int(nt)].append([mem] + [_num(r[c]) if c is not None and c < len(r)
                                    else np.nan for c in mcols])
    return {k: np.array(sorted(v, key=lambda t: t[0]), dtype=float)
            for k, v in by.items()}


def _xy(arr, mi):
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
        ax.plot(x, y, marker=marker, ls=ls, ms=6, lw=1.8, c=color, label=label,
                zorder=4 if ls == '-' else 3)
        ys_all.append(y)
        plotted = True
    if metric.logy:
        ax.set_yscale('log')
    elif metric.ppl and ys_all:
        ys = np.concatenate(ys_all)
        lo, hi = float(ys.min()), float(ys.max())
        pad = 0.08 * (hi - lo) if hi > lo else max(abs(lo) * 0.1, 1e-6)
        ax.set_ylim(lo - pad, hi + pad)
    ax.set_title(f'{metric.ylabel.split(" (")[0]}  (n_token={seqlen})', fontsize=12)
    ax.set_xlabel('Memory (GB)')
    ax.set_ylabel(metric.ylabel)
    ax.grid(c='0.85', which='both')
    if not plotted:
        ax.text(0.5, 0.5, 'no data yet', transform=ax.transAxes,
                ha='center', va='center', color='0.55', fontsize=13)


def main():
    series = [(lbl, c, m, ls, load(d)) for lbl, d, c, m, ls in SOURCES]

    print(f'{"series":22} ' + ' '.join(f'{s:>24}' for s in SEQLENS))
    for label, _, _, _, data in series:
        cells = []
        for sl in SEQLENS:
            arr = data.get(sl)
            if arr is None:
                cells.append('-')
                continue
            got = '/'.join(str(int(np.isfinite(arr[:, 1 + i]).sum()))
                           for i in range(len(METRICS)))
            cells.append(f'n={len(arr)} c4/jsd/lb/ru={got}')
        print(f'{label:22} ' + ' '.join(f'{c:>24}' for c in cells))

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

    handles = [plt.Line2D([], [], color=c, marker=m, ls=ls, ms=6, lw=1.8, label=lbl)
               for lbl, c, m, ls, _ in series]
    fig.legend(handles=handles, loc='upper center', ncol=len(handles),
               fontsize=12, frameon=False, bbox_to_anchor=(0.5, 0.975))
    fig.suptitle('Llama-3.1-8B-Instruct — four search methods, all with the '
                 'RULER-calibrated tie-break  ·  objective: wt2_jsd_pp128_s32',
                 y=1.0, fontsize=15)
    plt.tight_layout(rect=(0, 0, 1, 0.955))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    plt.savefig(OUT, dpi=200, bbox_inches='tight')
    print(f'\nsaved: {OUT}')


if __name__ == '__main__':
    main()
