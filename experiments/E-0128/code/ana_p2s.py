"""E-0128 p2s analysis (login node, numpy only). usage: python3 code/ana_p2s.py <p2s cells root dir with full128/ full32/ s40_8/ ...> > results/p2s/tables.md
Per (run dir, stride): cells <arm>_m<M>_s<stride>.json from strided128_p2s.py. Joins results/p2s/p6_stored.json (E-0118 p6 accuracy + stored last512 of the decode-replay protocol).
Reports: A0 floor; Spearman(JSD, accuracy) over cells with accuracy (all non-SPK p6 cells / no-compaction cells), same-cell stored last512; per-cap argmin vs the most accurate cell;
Spearman(new, stored last512); seconds per plan."""
import json, os, sys, glob
import numpy as np
root = sys.argv[1]; ST = json.load(open(os.path.join(os.path.dirname(__file__), '../results/p2s/p6_stored.json')))
S = {(r['arm'], r['M']): r for r in ST}


def rank(x):
    x = np.asarray(x, float); o = np.argsort(x, kind='stable'); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1: r[m] = r[m].mean()
    return r


def sp(a, b):
    if len(a) < 3: return float('nan')
    ra, rb = rank(a), rank(b); ra -= ra.mean(); rb -= rb.mean(); d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else float('nan')


def load(d):
    out = {}
    for f in glob.glob(f'{d}/*_s*.json'):
        j = json.load(open(f)); out.setdefault(j['stride'], {})[(j['arm'], j['M'])] = j
    return out


runs = {}
for d in sorted(glob.glob(f'{root}/*/')):
    for st, cells in load(d).items(): runs[(os.path.basename(d.rstrip('/')), st)] = cells
ref120 = {}
for (name, st), cells in runs.items():
    if name.startswith('full'):
        for k, j in cells.items(): ref120[k] = j
nocomp = {k for k, j in ref120.items() if j['n_trace_would_compact'] == 0 and k[0] != 'A0'}
print('# p2s tables (JSD x1e3 = milli-nats; negative Spearman with accuracy = same order)\n')
for (name, st), cells in sorted(runs.items()):
    n = next(iter(cells.values()))['n']; secs = [j['sec'] for k, j in cells.items() if k[0] != 'A0']
    a0 = cells.get(('A0', 0))
    print(f'## {name} stride {st}: {len(cells)} cells, {n} traces; sec/plan mean {np.mean(secs):.1f} (min {min(secs):.1f}, max {max(secs):.1f}); A0 floor last512 {1e3 * a0["last512"]:.4f}e-3' if a0 else
          f'## {name} stride {st}: {len(cells)} cells, {n} traces; sec/plan mean {np.mean(secs):.1f}')
    ks = [k for k in cells if k[0] != 'A0' and k in S]
    bad = [k for k in cells if cells[k]['count_not_one'] or cells[k]['preempted']]
    print(f'- count_not_one / preempted cells: {bad}')
    for label, sel in (('all non-SPK cells', ks), ('no-compaction cells', [k for k in ks if k in nocomp])):
        ka = [k for k in sel if S[k]['acc'] is not None]
        new = [cells[k]['last512'] for k in ka]; acc = [S[k]['acc'] for k in ka]; old = [S[k]['last512'] for k in ka]
        print(f'- {label}: with accuracy n={len(ka)}: Spearman(new, acc) {sp(new, acc):+.3f}; stored last512 on the same cells {sp(old, acc):+.3f}; | all n={len(sel)}: Spearman(new, stored last512) '
              f'{sp([cells[k]["last512"] for k in sel], [S[k]["last512"] for k in sel]):+.3f}')
    print('\n| M | most accurate (acc) | argmin new | acc of pick | argmin stored last512 | regret new | regret stored |\n|---|---|---|---|---|---|---|')
    for M in sorted({k[1] for k in ks}):
        ca = [k for k in ks if k[1] == M and S[k]['acc'] is not None]
        if len(ca) < 2: continue
        best = max(ca, key=lambda k: S[k]['acc']); pn = min(ca, key=lambda k: cells[k]['last512']); po = min(ca, key=lambda k: S[k]['last512'])
        print(f'| {M} | {best[0]} ({S[best]["acc"]:.1f}) | {pn[0]} | {S[pn]["acc"]:.1f} | {po[0]} | {S[best]["acc"] - S[pn]["acc"]:+.1f} | {S[best]["acc"] - S[po]["acc"]:+.1f} |')
    print()
    print('| cell | acc | new x1e3 | stored last512 x1e3 | compacting traces (of 120) | sec |\n|---|---|---|---|---|---|')
    for k in sorted(ks, key=lambda k: (k[1], k[0])):
        j = cells[k]; print(f'| {k[0]}@{k[1]} | {S[k]["acc"] if S[k]["acc"] is not None else "n/a"} | {1e3 * j["last512"]:.4f} | {1e3 * S[k]["last512"]:.4f} | {ref120[k]["n_trace_would_compact"] if k in ref120 else "?"} | {j["sec"]:.1f} |')
    print()
