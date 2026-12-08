"""Architecture-SELECTION regret: what should post_search rank the budget box by?

Question: post_search::select_joint ranks the in-box archs by the second_search
archive's stored loss (wikitext2 JSD) and benchmarks the top-N. Does that find
the arch with the best long-context accuracy — and if not, what does?

Data source — 50 REAL deployment architectures, not a simulation:
  * the `-n 5` post_search sweep (10 memory budgets x top-5) gave every arch a
    full RULER@16384 n=50 score  ->  the GROUND TRUTH here
  * those 50 archs were re-pooled as a correlation.py arch pool (joined to
    their RULER labels by arch_sha8, 50/50 exact) and measured twice more:
      - 11 registry proxy metrics          (~11.1 min/arch for the panel)
      - RULER at --ruler_sample 5          (2.5 min/arch)   "mini-RULER"
    pool: save/correlation_top5/2609021500_Llama-3.1-8B-Instruct_..._n50_s0_...

REGRET = (best true RULER among the 5 archs of a budget) - (true RULER of the
arch the rule picks), averaged over the 10 budgets. Lower is better; 0 = oracle.

Note --ruler_sample is passed to the dataset BUILDER, so the n=5 prompts are
freshly generated, NOT a subset of the n=50 set. All 50 archs do share one n=5
prompt set (_prompt_set_sha 3716cf76...), so the ranking comparison is paired.

Colors: dataviz reference palette slots 1-3 (#2a78d6 / #eb6834 / #1baf7a),
the documented all-pairs-validated triple; everything non-focal is de-emphasis
gray (emphasis form — one series is the point, the rest are context).

Outputs (this dir):
    selection_regret_by_signal.png   emphasis bar: regret of every ranking rule
    selection_regret_vs_cost.png     regret vs measured GPU-min/arch
    selection_per_budget_picks.png   per-budget: the 5 archs and who picks what
    selection_mini_vs_full_ruler.png mini-RULER n=5 vs full RULER n=50, 50 archs
"""
import os, re, csv, json, glob
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
POOL = glob.glob(os.path.join(ROOT, 'save', 'correlation_top5', '2609021500_*'))[0]
CANARY_LOG = '/home1/leesangjun/out/actquant/correlation_eval/838824.out'
PS_LOG = '/home1/leesangjun/out/actquant/post_search'   # the -n 5 run's own metrics

# ── palette (dataviz reference instance) ──
S1, S2, S3 = '#2a78d6', '#eb6834', '#1baf7a'      # focal / baseline / oracle
GRAY, INK, INK2, GRID = '#b8b7b1', '#0b0b0b', '#52514e', '#e8e7e2'
CURRENT = 'wt2_jsd_pp128_s32'
NOT_A_METRIC = {'idx', 'memory', 'n_token', 'wbits', 'kvbits', 'kbits', 'vbits',
                'kvdim', 'kdim', 'vdim', 'eff_kvbits', 'eff_kbits', 'eff_vbits'}


def load():
    prov = list(csv.DictReader(open(os.path.join(POOL, 'top5_provenance.csv'))))
    truth = {int(r['idx']): float(r['ruler_avg']) for r in prov}
    budget = {int(r['idx']): float(r['budget_mid']) for r in prov}
    slot = {int(r['idx']): int(r['arch_slot']) for r in prov}
    mini, prox = {}, {}
    for f in glob.glob(os.path.join(POOL, 'm_*', 'result_*.json')):
        i = int(re.search(r'result_(\d+)\.json', f).group(1))
        d = json.load(open(f))
        t = [float(v) for k, v in d.get('ruler', {}).items() if not k.startswith('_')]
        if t:
            mini[i] = float(np.mean(t))
        prox[i] = {k: v for k, v in d.items()
                   if isinstance(v, (int, float)) and not k.startswith('_')
                   and k not in NOT_A_METRIC}
    # post_search measured its OWN --metric_tasks on these archs (incl. the
    # CURRENT selection objective wt2_jsd_pp128_s32, which the correlation pool
    # did not re-measure). Merge them in, keyed by (job, arch slot).
    byjs = {(int(r['post_search_job']), int(r['arch_slot'])): int(r['idx']) for r in prov}
    for j in sorted({int(r['post_search_job']) for r in prov}):
        f = os.path.join(PS_LOG, f'{j}.out')
        if not os.path.exists(f):
            continue
        txt = open(f, errors='ignore').read()
        for k, key, val in re.findall(r'\[(\d)\] (\w+): ([0-9.]+)  \(group', txt):
            i = byjs.get((j, int(k)))
            if i is not None:
                prox.setdefault(i, {}).setdefault(key, float(val))
    boxes = {}
    for i in truth:
        boxes.setdefault(budget[i], []).append(i)
    boxes = {k: sorted(v, key=lambda i: slot[i]) for k, v in sorted(boxes.items())}
    return truth, mini, prox, boxes, slot


def metric_cost():
    """MEASURED seconds per metric, parsed from the canary log (not assumed)."""
    if not os.path.exists(CANARY_LOG):
        return {}, np.nan
    txt = open(CANARY_LOG, errors='ignore').read()
    c = {k: float(v) for k, v in
         re.findall(r'\[correlation/eval\]   (\S+) = [-0-9.eE]+  \(([0-9.]+)s\)', txt)}
    return c, sum(c.values())


def regrets(truth, mini, prox, boxes):
    keys = sorted(set.intersection(*[set(prox[i]) for i in prox]))
    out = {}
    for k in keys:
        r = [max(truth[i] for i in ids) - truth[min(ids, key=lambda i: prox[i][k])]
             for ids in boxes.values()]
        h = sum(1 for ids in boxes.values()
                if truth[min(ids, key=lambda i: prox[i][k])] == max(truth[i] for i in ids))
        out[k] = (np.mean(r) * 100, h)
    r = [max(truth[i] for i in ids) - truth[max(ids, key=lambda i: mini[i])]
         for ids in boxes.values()]
    h = sum(1 for ids in boxes.values()
            if truth[max(ids, key=lambda i: mini[i])] == max(truth[i] for i in ids))
    out['mini-RULER n=5'] = (np.mean(r) * 100, h)
    return out


def fig_by_signal(reg, out):
    order = sorted(reg, key=lambda k: reg[k][0])
    vals = [reg[k][0] for k in order]
    cols = [S1 if k == 'mini-RULER n=5' else S2 if k == CURRENT else GRAY
            for k in order]
    fig, ax = plt.subplots(figsize=(9.6, 0.42 * len(order) + 2.1))
    y = np.arange(len(order))[::-1]
    ax.barh(y, vals, color=cols, height=0.62, zorder=3)
    for yi, k, v in zip(y, order, vals):
        ax.text(v + 0.08, yi, f'{v:.2f}', va='center', ha='left', fontsize=9,
                color=INK, fontweight='bold' if k in (CURRENT, 'mini-RULER n=5') else 'normal')
        ax.text(-0.08, yi, f'{reg[k][1]}/10', va='center', ha='right',
                fontsize=8, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([('mini-RULER n=5  (a downsampled benchmark)'
                         if k == 'mini-RULER n=5' else
                         k + '   ← current objective' if k == CURRENT else k)
                        for k in order], fontsize=9, color=INK)
    ax.set_xlabel('mean selection regret over 10 budgets  (RULER points, lower is better)',
                  fontsize=9.5, color=INK2)
    ax.set_title('What should post_search rank the budget box by?\n'
                 'Llama-3.1-8B · 10 budgets × top-5 archs\n'
                 'ground truth = RULER@16384 n=50',
                 fontsize=11, color=INK, loc='left', pad=10)
    ax.set_xlim(-1.35, max(vals) * 1.16)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(GRID); ax.tick_params(colors=INK2, length=0)
    ax.text(-1.33, y[0] + 1.05, 'picks the\nbest of 5', fontsize=7.5, color=INK2,
            ha='left', va='center')
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig); print('wrote', out)


def fig_cost(reg, panel_s, per_metric, out):
    best_proxy = min((k for k in reg if k != 'mini-RULER n=5'), key=lambda k: reg[k][0])
    pts = [('current objective\n(wt2_jsd_pp128_s32)', per_metric.get(CURRENT, 60) / 60,
            reg[CURRENT][0], S2),
           (f'best single proxy\n({best_proxy})', per_metric.get(best_proxy, 60) / 60,
            reg[best_proxy][0], GRAY),
           ('11-metric panel: pay for all 11,\nget its best member', panel_s / 60,
            reg[best_proxy][0], GRAY),
           ('mini-RULER n=5', 2.5, reg['mini-RULER n=5'][0], S1),
           ('full RULER n=50 = the ground\ntruth, so regret is 0 by definition',
            29.0, 0.0, S3)]
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    for lab, x, yv, c in pts:
        ax.scatter([x], [yv], s=140, color=c, zorder=3, edgecolor='white', lw=1.6)
        ax.annotate(lab, (x, yv), textcoords='offset points',
                    xytext=(10, 10 if yv < 4 else -26), fontsize=8.6, color=INK)
    ax.set_xscale('log')
    ax.set_xlabel('measured GPU cost per architecture  (minutes, log scale)',
                  fontsize=9.5, color=INK2)
    ax.set_ylabel('mean selection regret  (RULER points)', fontsize=9.5, color=INK2)
    ax.set_title('Regret vs cost — a downsampled benchmark dominates the proxies\n'
                 'both axes measured on the same 50 deployment archs',
                 fontsize=11.5, color=INK, loc='left', pad=12)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('bottom', 'left'): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2); ax.set_ylim(-0.7, max(v[2] for v in pts) * 1.25)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig); print('wrote', out)


def fig_boxes(truth, mini, prox, boxes, out):
    fig, ax = plt.subplots(figsize=(9.8, 6.4))
    ys = []
    for r, (b, ids) in enumerate(boxes.items()):
        y = len(boxes) - r
        ys.append((y, b))
        v = np.array([truth[i] * 100 for i in ids])
        ax.plot([v.min(), v.max()], [y, y], color=GRID, lw=2.4, solid_capstyle='round',
                zorder=1)
        ax.scatter(v, [y] * len(v), s=26, color=GRAY, zorder=2)
        bi = ids[int(np.argmax([truth[i] for i in ids]))]
        ci = min(ids, key=lambda i: prox[i][CURRENT])
        mi = max(ids, key=lambda i: mini[i])
        ax.scatter([truth[bi] * 100], [y], s=190, facecolor='none', edgecolor=S3,
                   lw=2.0, zorder=3)
        ax.scatter([truth[ci] * 100], [y], s=62, color=S2, marker='v', zorder=4,
                   edgecolor='white', lw=0.8)
        ax.scatter([truth[mi] * 100], [y], s=62, color=S1, marker='^', zorder=5,
                   edgecolor='white', lw=0.8)
    ax.set_yticks([y for y, _ in ys])
    ax.set_yticklabels([f'{b/1e9:.2f} GB' for _, b in ys], fontsize=9, color=INK)
    ax.set_ylim(0.3, len(boxes) + 0.7)
    ax.set_xlabel('true RULER@16384 n=50  (points)', fontsize=9.5, color=INK2)
    ax.set_title('Each budget\'s five candidate architectures, and who picks which\n'
                 'grey dots = the 5 archs benchmarked at that budget',
                 fontsize=11.5, color=INK, loc='left', pad=12)
    h = [plt.Line2D([], [], marker='o', ls='', mfc='none', mec=S3, mew=2, ms=12,
                    label='best of the 5 (oracle)'),
         plt.Line2D([], [], marker='^', ls='', color=S1, ms=9, label='mini-RULER n=5 picks'),
         plt.Line2D([], [], marker='v', ls='', color=S2, ms=9,
                    label='current objective picks')]
    ax.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, -0.09), ncol=3,
              frameon=False, fontsize=9, labelcolor=INK2)
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(GRID); ax.tick_params(colors=INK2, length=0)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig); print('wrote', out)


def fig_scatter(truth, mini, out):
    ks = sorted(mini)
    x = np.array([mini[i] * 100 for i in ks]); y = np.array([truth[i] * 100 for i in ks])
    rho = stats.spearmanr(x, y).statistic
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    lo, hi = min(x.min(), y.min()) - 4, max(x.max(), y.max()) + 4
    ax.plot([lo, hi], [lo, hi], color=GRAY, lw=1.4, ls='--', zorder=1)
    ax.scatter(x, y, s=46, color=S1, alpha=0.82, zorder=3, edgecolor='white', lw=0.7)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel('mini-RULER n=5  (2.5 min/arch)', fontsize=9.5, color=INK2)
    ax.set_ylabel('full RULER n=50  (29 min/arch)', fontsize=9.5, color=INK2)
    ax.set_title('A 12x cheaper benchmark keeps the ORDER\n'
                 f'50 deployment archs · Spearman rho = {rho:.4f} · '
                 f'mean |error| {np.mean(np.abs(x - y)):.2f} pts',
                 fontsize=11.5, color=INK, loc='left', pad=12)
    ax.text(0.03, 0.94, 'dashed = identity', transform=ax.transAxes,
            fontsize=8.5, color=INK2)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('bottom', 'left'): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig); print('wrote', out)


if __name__ == '__main__':
    truth, mini, prox, boxes, slot = load()
    print(f'{len(truth)} archs, {len(boxes)} budgets, mini-RULER for {len(mini)}')
    per_metric, panel_s = metric_cost()
    print(f'measured proxy panel cost: {panel_s:.0f}s = {panel_s/60:.1f} min/arch')
    reg = regrets(truth, mini, prox, boxes)
    fig_by_signal(reg, os.path.join(HERE, 'selection_regret_by_signal.png'))
    fig_cost(reg, panel_s, per_metric, os.path.join(HERE, 'selection_regret_vs_cost.png'))
    fig_boxes(truth, mini, prox, boxes, os.path.join(HERE, 'selection_per_budget_picks.png'))
    fig_scatter(truth, mini, os.path.join(HERE, 'selection_mini_vs_full_ruler.png'))
