"""E-0122 p1 analysis (numpy/scipy only, login node).  Descriptive; no threshold decides anything.
Inputs: jsd122 cell files <D>/cells/<arm>_m<M>.{json,npz} (+ teacher), E-0118 p6 analysis json (MATH-trace scores + p5/p1-p3 accuracy per cell).
Per cell and new-trace variant (whole, last512, strided, pos0-2K..pos8-16K, nll_whole, top1_whole; mean over items of per-item means):
  - Spearman / Kendall of the new score vs (i) the p6 MATH-trace score (last512 and whole) and (ii) the cell accuracy (p5 / p1-p3 rows, 120 MATH-train items x 3 seeds), pooled
  - per cap: Spearman within the cap (arms at that cap), argmin arm of the new score, argmin of p6 last512, argmax accuracy
  - subsamples of 30 / 60 / 120 traces (200 draws; 30 / 60 without replacement, 120 bootstrap): per cap the share of draws whose argmin (last512) equals the full-120 argmin
    and the accuracy argmax; pooled Spearman vs accuracy (mean, 5-95 %)
  python3 ana122.py <D> <teacher.pt> <p6 ana json> <out.json> <tables.md>"""
import json, sys, re, os, glob, collections
import numpy as np
from scipy.stats import spearmanr, kendalltau
D, TF, P6, OUT, MD = sys.argv[1:6]


def LD(f):
    b = f[:-3] if f.endswith('.pt') else f; d = json.load(open(b + '.json')); d.update(dict(np.load(b + '.npz'))); return d
T = LD(TF); ids, lens, base = T['ids'], T['lens'], T['base']; tnll = -T['tok_lp'].astype(np.float64)
TINFO = {k: T['info'].get(k) for k in ('tail_mass_mean', 'tail_mass_p99', 'trace_tok_in_topK', 'trace_nll_mean', 'sec', 'proc_sec', 'gpu')}; del T
POS = [(0, 2048), (2048, 4096), (4096, 8192), (8192, 16384)]; PN = ['pos0-2K', 'pos2-4K', 'pos4-8K', 'pos8-16K']
VAR = ['whole', 'last512', 'strided'] + PN + ['nll_whole', 'top1_whole']
n_it = len(ids)
def item_scores(j, nl, t1):
    out = np.zeros((n_it, len(VAR)))
    for n in range(n_it):
        s = slice(base[n], base[n] + lens[n]); x = j[s]; L = lens[n]; g = np.arange(L)
        r = [x.mean(), x[-512:].mean(), x[(g % 512) < 32].mean()] + [x[lo:hi].mean() if L > lo else np.nan for lo, hi in POS] + [(nl[s] - tnll[s]).mean(), 1 - t1[s].mean()]
        out[n] = r
    return out
CELL, INFO = {}, {}
for f in sorted(glob.glob(f'{D}/cells/*.pt')):
    m = re.match(r'(.+)_m(\d+)\.pt$', os.path.basename(f)); lab, M = m.group(1), int(m.group(2)); d = LD(f); i = d['info']
    assert d['ids'] == ids and d['lens'] == lens and i['count_not_one'] == 0 and i['n_token_mismatch'] == 0 and i['preempted'] == 0, (f, i['count_not_one'], i['n_token_mismatch'], i['preempted'])
    CELL[(lab, M)] = item_scores(d['jsd'].astype(np.float64), d['nll'].astype(np.float64), d['top1'].astype(np.float64))
    INFO[(lab, M)] = dict(proc_sec=i['proc_sec'], sec=i['sec'], jsd_tok_mean=i['jsd_mean'], gpu=i['gpu'])
P = json.load(open(P6)); P6C = {(c['arm'], c['M']): c for c in P['cells']}
cells = sorted(c for c in CELL if c in P6C); V = {v: k for k, v in enumerate(VAR)}
sc = {c: {v: float(np.nanmean(CELL[c][:, V[v]])) for v in VAR} for c in cells}
acc = {c: P6C[c]['acc'] for c in cells}; p6 = {c: P6C[c]['score'] for c in cells}
def corr(x, y):
    if len(x) < 3: return dict(spearman=None, kendall=None, n=len(x))
    return dict(spearman=float(spearmanr(x, y).statistic), kendall=float(kendalltau(x, y).statistic), n=len(x))
res = dict(teacher=TINFO, n_traces=n_it, tokens=int(sum(lens)), cells=[dict(arm=c[0], M=c[1], acc=acc[c], score=sc[c], p6_last512=p6[c]['last512'], p6_whole=p6[c]['whole'], info=INFO[c]) for c in cells], pooled={}, per_cap={}, subsample={})
for v in VAR:
    x = [sc[c][v] for c in cells]
    res['pooled'][v] = dict(vs_p6_last512=corr(x, [p6[c]['last512'] for c in cells]), vs_p6_whole=corr(x, [p6[c]['whole'] for c in cells]), vs_acc=corr(x, [acc[c] for c in cells]))
res['pooled']['p6_last512_vs_acc'] = corr([p6[c]['last512'] for c in cells], [acc[c] for c in cells])
caps = sorted({c[1] for c in cells})
for M in caps:
    cc = [c for c in cells if c[1] == M]
    if len(cc) < 2: continue
    best = max(cc, key=lambda c: acc[c]); p6pick = min(cc, key=lambda c: p6[c]['last512'])
    r = dict(arms=[c[0] for c in cc], acc_best=best[0], p6_last512_argmin=p6pick[0], variants={})
    for v in ('whole', 'last512', 'pos8-16K'):
        pick = min(cc, key=lambda c: sc[c][v]); r['variants'][v] = dict(argmin=pick[0], eq_p6_argmin=pick == p6pick, eq_acc_best=pick == best, acc_of_pick=acc[pick],
                                                                       within_vs_acc=corr([sc[c][v] for c in cc], [acc[c] for c in cc]), within_vs_p6=corr([sc[c][v] for c in cc], [p6[c]['last512'] for c in cc]))
    res['per_cap'][M] = r
rng = np.random.default_rng(122); full_arg = {M: min([c for c in cells if c[1] == M], key=lambda c: sc[c]['last512'])[0] for M in res['per_cap']}
best_arg = {M: res['per_cap'][M]['acc_best'] for M in res['per_cap']}
for n in (30, 60, 120):
    agree, agree_acc, rho = collections.defaultdict(int), collections.defaultdict(int), []
    for _ in range(200):
        idx = rng.choice(n_it, n, replace=(n == n_it))
        s_ = {c: float(np.nanmean(CELL[c][idx, V['last512']])) for c in cells}
        for M in res['per_cap']:
            pk = min([c for c in cells if c[1] == M], key=lambda c: s_[c])[0]; agree[M] += pk == full_arg[M]; agree_acc[M] += pk == best_arg[M]
        rho.append(spearmanr([s_[c] for c in cells], [acc[c] for c in cells]).statistic)
    res['subsample'][n] = dict(argmin_eq_full120={M: agree[M] / 200 for M in agree}, argmin_eq_acc_best={M: agree_acc[M] / 200 for M in agree_acc}, rho_mean=float(np.mean(rho)), rho_p5=float(np.percentile(rho, 5)), rho_p95=float(np.percentile(rho, 95)))
res['cost_gpu_sec_mean'] = float(np.mean([INFO[c]['proc_sec'] for c in cells])); res['cost_by_arm'] = {a: float(np.mean([INFO[c]['proc_sec'] for c in INFO if c[0] == a])) for a in sorted({c[0] for c in INFO})}
res['cells_not_in_p6_table'] = sorted(f'{c[0]}@{c[1]}' for c in CELL if c not in P6C)
json.dump(res, open(OUT, 'w'), indent=1, default=float)
f = lambda x: 'n/a' if x is None else f'{x:+.3f}'
L = [f'# E-0122 probe p1 (non-benchmark A0 traces, {n_it} traces, {sum(lens)} tokens; descriptive)', '', f'teacher: {json.dumps(TINFO)}', '', f'cells scored: {len(cells)} ; not scored (budget / failed): see report', '',
     '## cells (JSD x 1e3 = milli-nats; acc = p5/p1-p3 accuracy on MATH-train dev items; p6 = last512 / whole on the MATH traces)', '',
     '| M | arm | acc | new whole | new last512 | new strided | new pos8-16K | p6 whole | p6 last512 | proc s |', '|' + '---|' * 9]
for c in sorted(cells, key=lambda c: (c[1], c[0])):
    s = sc[c]; L.append(f"| {c[1]} | {c[0]} | {acc[c]:.1f} | {1e3 * s['whole']:.3f} | {1e3 * s['last512']:.3f} | {1e3 * s['strided']:.3f} | {1e3 * s['pos8-16K']:.3f} | {1e3 * p6[c]['whole']:.3f} | {1e3 * p6[c]['last512']:.3f} | {INFO[c]['proc_sec']:.0f} |")
L += ['', '## pooled Spearman (Kendall) over all scored cells', '', '| variant | vs p6 last512 | vs p6 whole | vs accuracy |', '|---|---|---|---|']
for v in VAR:
    p = res['pooled'][v]; L.append(f"| {v} | {f(p['vs_p6_last512']['spearman'])} ({f(p['vs_p6_last512']['kendall'])}) | {f(p['vs_p6_whole']['spearman'])} ({f(p['vs_p6_whole']['kendall'])}) | {f(p['vs_acc']['spearman'])} ({f(p['vs_acc']['kendall'])}) |")
x = res['pooled']['p6_last512_vs_acc']; L += ['', f"reference: p6 last512 vs accuracy on the same {x['n']} cells: Spearman {f(x['spearman'])}, Kendall {f(x['kendall'])}", '', '## per cap', '', '| M | arms | acc best | p6 last512 argmin | new last512 argmin | new whole argmin | new pos8-16K argmin | within-cap rho(new last512, acc) |', '|' + '---|' * 8]
for M, r in res['per_cap'].items():
    v = r['variants']; L.append(f"| {M} | {','.join(r['arms'])} | {r['acc_best']} | {r['p6_last512_argmin']} | {v['last512']['argmin']} | {v['whole']['argmin']} | {v['pos8-16K']['argmin']} | {f(v['last512']['within_vs_acc']['spearman'])} |")
ag = [(sum(r['variants']['last512']['eq_p6_argmin'] for r in res['per_cap'].values()), sum(r['variants']['last512']['eq_acc_best'] for r in res['per_cap'].values()), len(res['per_cap']))]
L += ['', f'new last512 argmin = p6 last512 argmin in {ag[0][0]}/{ag[0][2]} caps; = accuracy best in {ag[0][1]}/{ag[0][2]} caps', '', '## trace-count subsamples (last512; 200 draws)', '', '| n traces | rho vs acc mean (5-95%) | argmin = full-120 argmin (share per cap) | argmin = acc best (share per cap) |', '|---|---|---|---|']
for n, r in res['subsample'].items():
    L.append(f"| {n} | {r['rho_mean']:+.3f} ({r['rho_p5']:+.3f}..{r['rho_p95']:+.3f}) | {', '.join(f'{M}:{v:.2f}' for M, v in r['argmin_eq_full120'].items())} | {', '.join(f'{M}:{v:.2f}' for M, v in r['argmin_eq_acc_best'].items())} |")
L += ['', f"GPU-s per cell (process wall): mean {res['cost_gpu_sec_mean']:.0f}; by arm {json.dumps({k: round(v) for k, v in res['cost_by_arm'].items()})}"]
open(MD, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L[:6]))
