"""E-0132 p5 analysis. usage: ana_p5.py <acc5 dir> <out.md>. Metric = ZebraLogic cell accuracy (primary) and exact-solve rate; pairs = (item, seed); item-mean difference, SE = sd/sqrt(n_items)."""
import sys, json, glob, numpy as np, collections
D, OUT = sys.argv[1], sys.argv[2]
ARMS = ['S20', 'S30', 'fp32', 'ALL16']; NM = dict(S20='K3-S20', S30='K3-S30', fp32='KIVI K3-fp32', ALL16='GGA+PW K3-ALL16')
R = {}
for a in ARMS:
    for cap in (96, 128):
        f = f'{D}/pu_K3-{a}_m{cap}.jsonl'
        try: R[(a, cap)] = {(r['id'], r['k']): r for r in map(json.loads, open(f))}
        except FileNotFoundError: pass
BINS = [('<4K', 0, 4096), ('4-8K', 4096, 8192), ('8-16K', 8192, 16384), ('capped', 16384, 10**9)]
def binof(r): return 'capped' if r['hit_cap'] else next(n for n, lo, hi in BINS[:3] if lo <= r['n_gen'] < hi)
def stat(pairs, key):
    by = collections.defaultdict(list)
    for (i, k), x, y in pairs: by[i].append(x[key] - y[key])
    m = np.array([np.mean(v) for v in by.values()]) * 100
    return (m.mean(), m.std(ddof=1) / np.sqrt(len(m)) if len(m) > 1 else float('nan'), len(m)) if len(m) else (float('nan'), float('nan'), 0)
out = ['# E-0132 p5 ZebraLogic (fresh 120, seeds 0/1, cap 16,384)\n']
out.append('accuracy (%; cell acc / exact), rows = 240 per cell:\n\n| cap | ' + ' | '.join(NM[a] for a in ARMS) + ' |\n|---|' + '---|' * len(ARMS))
for cap in (96, 128):
    c = []
    for a in ARMS:
        r = R.get((a, cap)); c.append(f'{100*np.mean([x["cell_acc"] for x in r.values()]):.1f} / {100*np.mean([x["exact"] for x in r.values()]):.1f} (n={len(r)})' if r else 'n/a')
    out.append(f'| {cap} | ' + ' | '.join(c) + ' |')
out.append('')
for key, nm in (('cell_acc', 'cell accuracy'), ('exact', 'exact-solve rate')):
    out.append(f'\n## paired {nm}: ours − baseline, pt ± SE over items (all rows; then by length bin of the KIVI row of the same (item, seed) at the same cap)\n')
    out.append('| cap | ours − base | all | <4K | 4-8K | 8-16K | capped |\n|---|---|---|---|---|---|---|')
    for cap in (96, 128):
        for o in ('S20', 'S30'):
            for b in ('fp32', 'ALL16'):
                if (o, cap) not in R or (b, cap) not in R: continue
                ks = sorted(set(R[(o, cap)]) & set(R[(b, cap)])); P = [(k, R[(o, cap)][k], R[(b, cap)][k]) for k in ks]
                kv = R.get(('fp32', cap), {}); cells = []
                for bn, _, _ in BINS:
                    Pb = [p for p in P if p[0] in kv and binof(kv[p[0]]) == bn]; s = stat(Pb, key)
                    cells.append(f'{s[0]:+.1f} ± {s[1]:.1f} ({len(Pb)} rows/{s[2]} it)' if s[2] > 1 else f'n/a ({len(Pb)} rows)')
                s = stat(P, key); out.append(f'| {cap} | {NM[o]} − {NM[b]} | {s[0]:+.1f} ± {s[1]:.1f} ({s[2]} it) | ' + ' | '.join(cells) + ' |')
out.append('\nlength distribution (share of rows by generated length, per cell):\n\n| cap | cell | <4K | 4-8K | 8-16K | capped | mean n_gen |\n|---|---|---|---|---|---|---|')
for cap in (96, 128):
    for a in ARMS:
        r = R.get((a, cap))
        if not r: continue
        c = collections.Counter(binof(x) for x in r.values()); n = len(r)
        out.append(f'| {cap} | {NM[a]} | ' + ' | '.join(f'{100*c[b[0]]/n:.0f}%' for b in BINS) + f' | {np.mean([x["n_gen"] for x in r.values()]):,.0f} |')
out.append('\nbytes (ledger_peak = max over rows, evicted = mean max(0, n_in + n_gen − Bb)):\n\n| cap | cell | M B | ledger_peak max B | fits M | mean evicted tok/row | over_rows (log) |\n|---|---|---|---|---|---|---|')
for cap in (96, 128):
    for a in ARMS:
        r = R.get((a, cap))
        if not r: continue
        pk = max((x.get('ledger_peak') or 0) for x in r.values()); ev = np.mean([max(0, x['n_in'] + x['n_gen'] - (x.get('Bb') or 10**9)) for x in r.values()])
        out.append(f'| {cap} | {NM[a]} | {cap*10**6:,} | {pk:,} | {"yes" if pk <= cap*10**6 else "NO"} | {ev:,.0f} | (see log) |')
s = '\n'.join(out); print(s); open(OUT, 'w').write(s + '\n')
