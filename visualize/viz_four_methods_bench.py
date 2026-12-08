"""viz_four_methods_bench.py — stage-2 methods vs the anchor-grid baseline (2026-09-29 rewrite).

The August version (HQQ-era arms, read from classified results.csv folders) is kept as
prev/viz_four_methods_bench_2608.py. This version plots the CURRENT deployment stack
(AWQ table + KV rotation + smargin objective, RULER@16K) straight from the post_search
logs, so an arm appears as soon as its runs finish:

  fig/stage2_ruler_vs_memory.png   RULER (seed 0) per memory budget, every arm, per model
  fig/stage2_ruler_delta.png       paired per-sample RULER difference vs the anchor grid per
                                   budget (95% bootstrap CI) + the 3-seed pooled comparisons of
                                   the NSGA stage 2 (incl. the extra low budgets, drawn between ticks)
  fig/stage2_wkv_plane.png         each arm's measured stage-2 archive on the (wbits, eff_kvbits)
                                   plane (stage 2 itself uses no memory), coloured by the search
                                   objective, with the per-budget picks post_search made from it
  fig/stage2_proxy_per_box.png     best objective value inside each post_search budget box

An arm is identified by the path of its --second_expr (not by a run id), so pending arms are
simply drawn once their logs exist. Run on the login node (no GPU / torch needed):

    python visualize/viz_four_methods_bench.py
"""
import ast
import glob
import json
import os
import re
import sys
import types

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
try:
    import torch  # noqa: F401
except ImportError:                       # get_net_info does not need torch; utils.func imports it
    sys.modules['torch'] = types.ModuleType('torch')
from utils.func import get_net_info  # noqa: E402

LOG = '/home1/leesangjun/out/actquant/post_search'
FIG = os.path.join(REPO, 'visualize', 'fig')
GS = {'w': 128, 'k': 128, 'v': 128}

MODELS = {
    'Llama-3.1-8B-Instruct': dict(config='config/llama.json', low=4.6, mid=5.1),
    'Qwen2.5-7B-Instruct': dict(config='config/qwen2.json', low=4.5, mid=5.0),
}
# label -> (regex on the --second_expr path, stage-2 archive glob for the plane plot, colour, marker, ls)
ARMS = [
    ('anchor grid (baseline, 221)', r'anchor_grid/{m}_smargin/measured', 'save/awq_table/anchor_grid/{m}_smargin/measured/iter_0.stats', '#555555', 's', '--'),
    ('NSGA3-500 (baseline)', r'baseline_search/26092(61356|70142)_{m}_baseline_joint_awq_table', None, '#9E9E9E', 'x', ':'),
    ('MCKP (baseline)', r'search/mckp/26092(62138|70141)_{m}_wbits-eff_kvbits', None, '#BDBDBD', '^', ':'),
    ('NSGA stage 2, grid in DOE (~3.5k)', r'second_search/2609270532_{m}_joint', 'save/second_search/2609270532_{m}_joint*/iter_60.stats', '#1F4E9E', 'o', '-'),
    ('composition W/KV (~230-340)', r'compose/{m}_wkv_measured', 'save/awq_table/compose/{m}_wkv_measured/iter_0.stats', '#E67E22', 'D', '-'),
    ('fine anchor grid U grid (~1k)', r'anchor_grid/{m}_smargin_fine_plus_coarse', 'save/awq_table/anchor_grid/{m}_smargin_fine_plus_coarse/measured/iter_0.stats', '#2E9E62', 'v', '-'),
    ('hybrid: composition + local search', r'compose/{m}_hybrid', 'save/awq_table/compose/{m}_hybrid/iter_*.stats', '#8E44AD', 'P', '-'),
]
BASE = ARMS[0][0]
# Pre-planned 3-seed replication at the budgets where the NSGA stage 2 and the grid differ
# (tests/bench_selection_regret.py findings 131 / 139): (budget GiB, pooled diff, lo, hi)
POOLED_3SEED = {
    'Llama-3.1-8B-Instruct': [(4.17, 1.16, -0.56, 2.97), (4.26, 5.51, 3.82, 7.18), (4.35, 2.76, 1.06, 4.36),
                              (4.44, -0.81, -2.20, 0.64), (4.62, 0.97, -0.12, 2.13), (4.71, 0.69, -0.18, 1.61),
                              (4.89, 0.03, -0.84, 0.86)],
    'Qwen2.5-7B-Instruct': [(4.03, 4.27, 2.82, 5.73), (4.30, 0.76, -0.57, 2.09), (5.30, 0.03, -0.67, 0.70)],
}
LOW_BAND = {'Llama-3.1-8B-Instruct': (1.72, 1.08, 2.37), 'Qwen2.5-7B-Instruct': (0.84, 0.50, 1.17)}


# ─────────────────────── data ───────────────────────
def _logs():
    out = []
    for f in glob.glob(os.path.join(LOG, '*.out')):
        try:
            txt = open(f, errors='ignore').read()
        except OSError:
            continue
        m = re.search(r"second_expr='([^']*)'", txt)
        pe = re.findall(r'Per-example RULER results saved to (\S+per_example\S*\.jsonl)', txt)
        if m and pe:
            arch = re.findall(r'^arch: (\{.*\})$', txt, re.M)
            out.append(dict(expr=m.group(1), path=pe[-1], arch=arch[-1] if arch else None, log=f))
    return out


def runs_for(logs, model, pattern):
    """budget (GiB, 2 dp) -> dict(scores={(task, idx): score}, arch=...) for one arm (latest log wins)."""
    rx = re.compile(pattern.format(m=re.escape(model)))
    res = {}
    for r in sorted(logs, key=lambda r: os.path.basename(r['log'])):
        if model not in r['expr'] or not rx.search(r['expr']):
            continue
        mm = re.search(r'memory_([0-9.]+)_([0-9.]+)', r['path'])
        if not mm:
            continue
        b = round((float(mm.group(1)) + float(mm.group(2))) / 2 / 2 ** 30, 2)
        p = r['path'] if os.path.isabs(r['path']) else os.path.join(REPO, r['path'])
        if not os.path.exists(p):
            continue
        sc = {(x['task'], x['sample_index']): x['score'] for x in map(json.loads, open(p))}
        res[b] = dict(scores=sc, acc=100 * np.mean(list(sc.values())), box=(float(mm.group(1)), float(mm.group(2))),
                      arch=ast.literal_eval(r['arch']) if r['arch'] else None)
    return res


def paired(a, b, rng, n=2000):
    ks = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in ks], float)
    if not len(d):
        return np.nan, np.nan, np.nan
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return 100 * d.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


# ─────────────────────── figures ───────────────────────
def fig_ruler(data):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    for ax, (model, arms) in zip(axes, data.items()):
        for label, _, _, color, marker, ls in ARMS:
            r = arms.get(label, {})
            if not r:
                continue
            b = sorted(r)
            ax.plot(b, [r[x]['acc'] for x in b], marker=marker, ls=ls, c=color, lw=1.8, ms=6,
                    label=f'{label} (n={len(b)})')
        cfg = MODELS[model]
        for x in (cfg['low'], cfg['mid']):
            ax.axvline(x, c='0.8', lw=1, zorder=0)
        ax.set_title(f'{model}: RULER@16K (seed 0) per memory budget')
        ax.set_xlabel('memory budget (GiB, n_token 16384)'); ax.set_ylabel('RULER avg (%)')
        ax.grid(c='0.9'); ax.legend(fontsize=8, loc='lower right')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'stage2_ruler_vs_memory.png'), dpi=140); plt.close(fig)


def fig_delta(data):
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 1, figsize=(15, 9.5))
    for ax, (model, arms) in zip(axes, data.items()):
        base = arms.get(BASE, {})
        others = [a for a in ARMS[1:] if arms.get(a[0])]
        w = 0.8 / max(len(others) + 1, 1)
        budgets = sorted(base)
        for j, (label, _, _, color, marker, _) in enumerate(others):
            r = arms[label]
            xs, ys, lo, hi = [], [], [], []
            for i, b in enumerate(budgets):
                if b not in r:
                    continue
                d, l, h = paired(r[b]['scores'], base[b]['scores'], rng)
                xs.append(i + (j - len(others) / 2) * w); ys.append(d); lo.append(d - l); hi.append(h - d)
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt=marker, c=color, ms=6, capsize=2, label=f'{label} - grid (seed 0)')
        # the pre-planned 3-seed pooled comparison of the NSGA stage 2
        pts = POOLED_3SEED[model]
        if pts and budgets:
            idx = [np.interp(p[0], budgets, np.arange(len(budgets))) + (0.42 if p[0] in budgets else 0.0) for p in pts]
            ax.errorbar(idx, [p[1] for p in pts], yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]],
                        fmt='*', c='#1F4E9E', ms=11, mfc='white', capsize=3, label='NSGA stage 2 - grid, 3 seeds pooled')
        ax.axhline(0, c='k', lw=0.8)
        ax.set_xticks(range(len(budgets))); ax.set_xticklabels([f'{b:.2f}' for b in budgets])
        lb = LOW_BAND[model]
        ax.set_title(f'{model}: paired RULER difference vs the anchor grid (95% CI) -- '
                     f'low band, NSGA stage 2, 3 seeds, all budgets: {lb[0]:+.2f} [{lb[1]:+.2f}, {lb[2]:+.2f}]')
        ax.set_xlabel('memory budget (GiB)'); ax.set_ylabel('RULER pts vs grid'); ax.grid(c='0.9', axis='y')
        ax.legend(fontsize=8, ncol=3, loc='lower left')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'stage2_ruler_delta.png'), dpi=140); plt.close(fig)


def _archive(pattern):
    fs = sorted(glob.glob(os.path.join(REPO, pattern)), key=lambda f: int(re.findall(r'iter_(\d+)', f)[-1]))
    return json.load(open(fs[-1]))['archive'] if fs else None


def fig_plane(data):
    arms = [a for a in ARMS if a[2] is not None]
    fig, axes = plt.subplots(len(MODELS), len(arms), figsize=(4.2 * len(arms), 4.0 * len(MODELS)), squeeze=False)
    for r, (model, cfg) in enumerate(MODELS.items()):
        conf = json.load(open(os.path.join(REPO, cfg['config'])))[model]
        allv = []
        cache = {}
        for label, _, pat, *_ in arms:
            A = _archive(pat.format(m=model))
            cache[label] = A
            if A:
                allv += [e[1] for e in A]
        vmin, vmax = (np.percentile(allv, 2), np.percentile(allv, 98)) if allv else (0, 1)
        for c, (label, _, pat, color, marker, _) in enumerate(arms):
            ax = axes[r][c]; A = cache[label]
            if not A:
                ax.text(0.5, 0.5, 'not measured yet', ha='center', va='center', transform=ax.transAxes, color='0.5')
                ax.set_title(f'{model.split("-")[0]}: {label}', fontsize=9); continue
            wb = np.array([e[2] if len(e) > 3 else get_net_info(e[0], conf, GS)['wbits'] for e in A])
            kv = np.array([e[3] if len(e) > 3 else get_net_info(e[0], conf, GS)['eff_kvbits'] for e in A])
            sc = ax.scatter(wb, kv, c=np.log([e[1] for e in A]), s=6, cmap='viridis_r',
                            vmin=np.log(vmin), vmax=np.log(vmax), linewidths=0)
            picks = data[model].get(label, {})
            for b, v in picks.items():
                if v['arch']:
                    ni = get_net_info(v['arch'], conf, GS)
                    ax.scatter(ni['wbits'], ni['eff_kvbits'], marker='*', s=90, c='red', edgecolors='k', lw=0.5, zorder=5)
            ax.set_title(f'{model.split("-")[0]}: {label}\n{len(A)} measured, red * = per-budget picks', fontsize=9)
            ax.set_xlabel('wbits'); ax.set_ylabel('eff_kvbits'); ax.set_xlim(2.2, 4.3); ax.set_ylim(1.0, 4.4)
            ax.grid(c='0.92')
        fig.colorbar(sc, ax=axes[r].tolist(), shrink=0.8, label='log search objective (smargin)')
    fig.subplots_adjust(hspace=0.45, wspace=0.28)
    fig.savefig(os.path.join(FIG, 'stage2_wkv_plane.png'), dpi=130, bbox_inches='tight'); plt.close(fig)


def fig_proxy(data):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, (model, cfg) in zip(axes, MODELS.items()):
        conf = json.load(open(os.path.join(REPO, cfg['config'])))[model]
        base_runs = data[model].get(BASE, {})
        base_b = sorted(base_runs)
        boxes = [base_runs[b]['box'] for b in base_b]          # the exact +-0.5% boxes post_search used
        base_v = None
        for label, _, pat, color, marker, ls in [a for a in ARMS if a[2] is not None]:
            A = _archive(pat.format(m=model))
            if not A:
                continue
            mem = np.array([get_net_info(e[0], conf, GS, n_token=16384, residual_length=128, attn_sink=8)['memory'] for e in A])
            v = np.array([min((A[i][1] for i in np.where((mem >= lo) & (mem <= hi))[0]), default=np.nan) for lo, hi in boxes])
            base_v = v if base_v is None else base_v
            ax.plot(base_b, 100 * (v / base_v - 1), marker=marker, ls=ls, c=color, lw=1.6,
                    label=f'{label}: mean {100 * np.nanmean(v / base_v - 1):+.1f}%')
        ax.axhline(0, c='k', lw=0.8)
        ax.set_title(f'{model.split("-Instruct")[0]}: best objective in each post_search box\n(vs the grid; 8 search docs, lower = better)', fontsize=11)
        ax.set_xlabel('memory budget (GiB)'); ax.set_ylabel('% vs anchor grid (lower = better)'); ax.grid(c='0.9')
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'stage2_proxy_per_box.png'), dpi=140); plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    logs = _logs()
    data = {m: {label: runs_for(logs, m, pat) for label, pat, *_ in ARMS} for m in MODELS}
    for m, arms in data.items():
        print(m + ': ' + ', '.join(f'{k.split(" (")[0]} {len(v)}' for k, v in arms.items()))
    fig_ruler(data); fig_delta(data); fig_proxy(data); fig_plane(data)
    for f in ('stage2_ruler_vs_memory', 'stage2_ruler_delta', 'stage2_proxy_per_box', 'stage2_wkv_plane'):
        print('->', os.path.join(FIG, f + '.png'))


if __name__ == '__main__':
    main()
