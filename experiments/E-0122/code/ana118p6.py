"""E-0118 p6 analysis: does a cheap teacher-forced JSD score rank the measured (cap, state plan) cells like accuracy?
Inputs: jsd118 cell files (<D>/cells/<arm>_m<M>.pt), the teacher file, the accuracy rows (score118 per_unit.jsonl of p1/p2/p3/p5).
Accuracy of a cell = mean over 120 items of the item's 3-seed mean (k 0, 1, 2); a cell enters only with all 360 rows.
Score variants (lower = closer to the teacher), all from the same per-token JSD; every variant is a mean over items of a per-item mean
(items weighted equally, as accuracy is):
  whole    every generated position                     last512  the item's last 512 positions (bins hold 30 items each)
  strided  positions g with g mod 512 < 32              pre512   the first 512 generated positions
  pos0-2K / pos2-4K / pos4-8K / pos8-16K               positions in [lo, hi) (items that reach lo)
  extra: nll_whole = whole-trace mean NLL of the trace token minus the teacher's (dNLL), top1 = 1 - top-1 agreement.
Reported: Spearman / Kendall (tau-b) of score vs accuracy over all cells (negative = ranks like accuracy); per cap: argmin-score plan,
most accurate plan, regret (pt) with the paired SE over items (3-seed means); per A0-length bin: the same rank correlation with the
bin-restricted score; GPU-seconds per cell per variant (process wall time on one GPU: start-up + decode to the last position the variant needs).
  python3 ana118p6.py <D> <teacher.pt> <per_unit files, comma> <out.json> [<tables.md>]"""
import json, sys, re, math, collections
import numpy as np


def LD(f):                                            # jsd118's .json + .npz copies of <name>.pt (no torch on the login node)
    b = f[:-3] if f.endswith('.pt') else f; d = json.load(open(b + '.json')); d.update(dict(np.load(b + '.npz'))); return d


from scipy.stats import spearmanr, kendalltau

D, TF, PU, OUT = sys.argv[1:5]; MD = sys.argv[5] if len(sys.argv) > 5 else None
items = json.load(open('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0118/items/pilot118.json')); BIN = {x['id']: x['bin'] for x in items}
BINS = ['2-4K', '4-8K', '8-12K', '12-16K']
# ---- accuracy
acc = collections.defaultdict(dict)
for f in PU.split(','):
    for l in open(f):
        r = json.loads(l); m = re.search(r'm(\d+)k(\d)$', r['arm']); assert m and int(m.group(1)) * 10 ** 6 == int(r['M']), r['arm']
        lab = r['arm'].split('_')[0]
        acc[(lab, int(r['M']) // 10 ** 6)][(r['id'], int(m.group(2)))] = float(r['value'])
ITEM = {}
for c, d in acc.items():
    if len(d) != 360: continue
    v = collections.defaultdict(list)
    for (i, k), x in d.items(): v[i].append(x)
    assert len(v) == 120 and all(len(x) == 3 for x in v.values()), c
    ITEM[c] = {i: float(np.mean(x)) for i, x in v.items()}
# ---- scores
T = LD(TF); ids, lens, base = T['ids'], T['lens'], T['base']; tnll = -T['tok_lp'].astype(np.float64)
TINFO = {k: T['info'].get(k) for k in ('tail_mass_mean', 'tail_mass_p99', 'trace_tok_in_topK', 'trace_tok_rank_le20', 'trace_nll_mean', 'sec', 'proc_sec', 'gpu')}; del T
POS = [(0, 2048), (2048, 4096), (4096, 8192), (8192, 16384)]; PN = ['pos0-2K', 'pos2-4K', 'pos4-8K', 'pos8-16K']
VAR = ['whole', 'last512', 'strided', 'pre512'] + PN + ['nll_whole', 'top1_whole']


def item_scores(j, nl, t1):
    out = {}
    for n, i in enumerate(ids):
        s = slice(base[n], base[n] + lens[n]); x = j[s]; L = lens[n]; g = np.arange(L)
        r = dict(whole=x.mean(), last512=x[-512:].mean(), strided=x[(g % 512) < 32].mean(), pre512=x[:512].mean(),
                 nll_whole=(nl[s] - tnll[s]).mean(), top1_whole=1 - t1[s].mean())
        for (lo, hi), pn in zip(POS, PN): r[pn] = x[lo:hi].mean() if L > lo else np.nan
        out[i] = r
    return out


import glob, os
CELL, INFO = {}, {}
for f in sorted(glob.glob(f'{D}/cells/*.pt')):
    m = re.match(r'(.+)_m(\d+)\.pt$', os.path.basename(f)); lab, M = m.group(1), int(m.group(2))
    d = LD(f); i = d['info']
    assert d['ids'] == ids and d['lens'] == lens and i['count_not_one'] == 0 and i['n_token_mismatch'] == 0 and i['preempted'] == 0, (f, i['count_not_one'], i['n_token_mismatch'], i['preempted'])
    CELL[(lab, M)] = item_scores(d['jsd'].astype(np.float64), d['nll'].astype(np.float64), d['top1'].astype(np.float64))
    INFO[(lab, M)] = dict(sec=i['sec'], proc_sec=i['proc_sec'], reach=i['reach'], gpu=i['gpu'], jsd_tok_mean=i['jsd_mean'], evict_rows=sum(1 for s in i.get('sim') or [] if s['rounds']),
                          e118=i.get('e118'), s32_dec_calls=(i.get('s32') or {}).get('dec_calls'), row0=(i.get('s32') or {}).get('row0_layer_prefills'))
# ---- pairs of known-answer runs
KA = {}
for a_, b_ in ((('ALL32f', 128), ('PK', 128)), (('PKref', 192), ('PK', 192))):
    fa, fb = f'{D}/cells/{a_[0]}_m{a_[1]}.pt', f'{D}/cells/{b_[0]}_m{b_[1]}.pt'
    if os.path.exists(fa) and os.path.exists(fb):
        A = LD(fa); B = LD(fb)
        dd = np.abs(A['jsd'] - B['jsd'])
        KA[f'{a_[0]}@{a_[1]} vs {b_[0]}@{b_[1]}'] = dict(max_abs=float(dd.max()), n_gt_1e6=int((dd > 1e-6).sum()), N=int(dd.size), bit_equal=bool(np.array_equal(A['jsd'], B['jsd'])),
                                                        max_abs_nll=float(np.abs(A['nll'] - B['nll']).max()), jsd_means=[float(A['jsd'].mean()), float(B['jsd'].mean())])
# ---- join
cells = sorted(c for c in CELL if c in ITEM and c[0] not in ('ALL32f', 'PKref'))
cells_noacc = sorted(c for c in CELL if c not in ITEM and c[0] not in ('ALL32f', 'PKref'))
acc_all = {c: 100 * np.mean(list(ITEM[c].values())) for c in cells}
acc_bin = {c: {b: 100 * np.mean([v for i, v in ITEM[c].items() if BIN[i] == b]) for b in BINS} for c in cells}
score = {c: {v: float(np.nanmean([CELL[c][i][v] for i in ids])) for v in VAR} for c in cells + cells_noacc}
score_bin = {c: {b: {v: float(np.nanmean([CELL[c][i][v] for i in ids if BIN[i] == b])) for v in VAR} for b in BINS} for c in cells}


def corr(xs, ys):
    if len(xs) < 3: return dict(spearman=None, kendall=None, n=len(xs))
    return dict(spearman=float(spearmanr(xs, ys).statistic), kendall=float(kendalltau(xs, ys).statistic), n=len(xs))


res = dict(teacher=TINFO, known_answer=KA, cells=[dict(arm=c[0], M=c[1], acc=acc_all[c], acc_bin=acc_bin[c], score=score[c], info=INFO[c]) for c in cells],
           cells_without_accuracy=[dict(arm=c[0], M=c[1], score=score[c], info=INFO[c]) for c in cells_noacc], overall={}, per_cap={}, per_bin={}, cost={})
for v in VAR:
    res['overall'][v] = corr([score[c][v] for c in cells], [acc_all[c] for c in cells])
    res['per_bin'][v] = {b: corr([score_bin[c][b][v] for c in cells], [acc_bin[c][b] for c in cells]) for b in BINS}
caps = sorted({c[1] for c in cells})
for M in caps:
    cc = [c for c in cells if c[1] == M]
    if len(cc) < 2: continue
    best = max(cc, key=lambda c: acc_all[c]); r = dict(arms=[c[0] for c in cc], best=best[0], best_acc=acc_all[best], variants={})
    for v in VAR:
        pick = min(cc, key=lambda c: score[c][v]); d = np.array([ITEM[best][i] - ITEM[pick][i] for i in ids]) * 100
        r['variants'][v] = dict(pick=pick[0], pick_acc=acc_all[pick], regret=float(d.mean()), se=float(d.std(ddof=1) / math.sqrt(len(d))), within=corr([score[c][v] for c in cc], [acc_all[c] for c in cc]),
                                rank_of_best_by_score=1 + sorted(cc, key=lambda c: score[c][v]).index(best))
    res['per_cap'][M] = r
# cost: process wall seconds on one GPU (start-up + decode until the last position the variant needs)
NEED = dict(whole=None, last512=None, strided=None, pre512='512', nll_whole=None, top1_whole=None, **{'pos0-2K': '2048', 'pos2-4K': '4096', 'pos4-8K': '8192', 'pos8-16K': None})
for v in VAR:
    xs = []
    for c in cells + cells_noacc:
        i = INFO[c]; init = i['proc_sec'] - i['sec']; xs.append(i['proc_sec'] if NEED[v] is None else init + (i['reach'][NEED[v]] or i['sec']))
    res['cost'][v] = dict(mean_gpu_sec=float(np.mean(xs)), min=float(np.min(xs)), max=float(np.max(xs)))
res['cost_by_arm'] = {a: float(np.mean([INFO[c]['proc_sec'] for c in INFO if c[0] == a])) for a in sorted({c[0] for c in INFO})}
json.dump(res, open(OUT, 'w'), indent=1, default=float)
# ---- tables
if MD:
    L = [f"teacher: {json.dumps(TINFO)}", '', '## known-answer', '']
    for k, x in KA.items(): L.append(f'- {k}: {json.dumps(x)}')
    L += ['', '## cells (score x 1e3 = mean JSD in milli-nats; dNLL in nats/token)', '', '| M | arm | acc | ' + ' | '.join(VAR) + ' | proc s |', '|' + '---|' * (len(VAR) + 4)]
    for c in sorted(cells + cells_noacc, key=lambda c: (c[1], c[0])):
        a_ = f'{acc_all[c]:.1f}' if c in acc_all else 'n/a'
        L.append(f'| {c[1]} | {c[0]} | {a_} | ' + ' | '.join(f'{score[c][v] * (1 if v in ("nll_whole", "top1_whole") else 1e3):.4f}' for v in VAR) + f' | {INFO[c]["proc_sec"]:.0f} |')
    L += ['', '## rank agreement over all cells (score vs accuracy; negative = same order)', '', '| variant | Spearman | Kendall | n | mean GPU-s/cell |', '|---|---|---|---|---|']
    for v in VAR:
        o = res['overall'][v]; L.append(f"| {v} | {o['spearman']:.3f} | {o['kendall']:.3f} | {o['n']} | {res['cost'][v]['mean_gpu_sec']:.0f} |" if o['spearman'] is not None else f'| {v} | - | - | {o["n"]} | |')
    L += ['', '## per cap: argmin-score pick vs most accurate plan (regret pt, paired SE over 120 items)', '', '| M | best (acc) | ' + ' | '.join(VAR) + ' |', '|' + '---|' * (len(VAR) + 2)]
    for M, r in res['per_cap'].items():
        L.append(f"| {M} | {r['best']} ({r['best_acc']:.1f}) | " + ' | '.join(f"{x['pick']} {x['regret']:+.1f} ({x['se']:.1f}) w{x['within']['spearman'] if x['within']['spearman'] is None else round(x['within']['spearman'], 2)}" for x in r['variants'].values()) + ' |')
    L += ['', '## per A0-length bin: Spearman of the bin-restricted score vs bin accuracy', '', '| variant | ' + ' | '.join(BINS) + ' |', '|' + '---|' * (len(BINS) + 1)]
    for v in VAR: L.append(f'| {v} | ' + ' | '.join(f"{res['per_bin'][v][b]['spearman']:.3f}" if res['per_bin'][v][b]['spearman'] is not None else '-' for b in BINS) + ' |')
    open(MD, 'w').write('\n'.join(L) + '\n')
print(json.dumps(dict(n_cells=len(cells), no_acc=len(cells_noacc), overall={v: res['overall'][v] for v in VAR}, ka=KA), default=float))
