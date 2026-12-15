"""E-0128 p5 analysis: joint ladder v2 (JL) vs K3-S30, K3-S20, K3-LS20, GGA+PW (K3-ALL16), KIVI (K3-fp32), on fresh120; (item, seed) pairs, per-item mean diff, SE clustered over items. Also by total-length bin.
usage: python3 ana_p5.py <jl_dir with pu_JL_m*_k*.jsonl> <E-0132 pu dirs ...> ; outputs markdown. Decision (exploratory): JL - GGA+PW >= +3 with LB(1 SE... diff - 1.96 SE) > 0 at both caps."""
import json, glob, sys, numpy as np, collections
JL = sys.argv[1]; DIRS = sys.argv[2:]
def load(pat, dirs):
    d = {}
    for D in dirs:
        for f in glob.glob(f'{D}/{pat}'):
            for l in open(f):
                r = json.loads(l); d[(r['id'], r['k'])] = r
    return d
def diff(a, b, sel=None):
    keys = sorted(set(a) & set(b)); it = collections.defaultdict(list)
    for k in keys:
        if sel is None or sel(a[k], b[k]): it[k[0]].append(a[k]['value'] - b[k]['value'])
    if not it: return None
    m = np.array([np.mean(v) for v in it.values()]); se = m.std(ddof=1) / np.sqrt(len(m)) if len(m) > 1 else float('nan')
    return 100 * m.mean(), 100 * se, sum(len(v) for v in it.values()), len(it)
CELLS = {'K3-S30': 'K3-S30', 'K3-S20': 'K3-S20', 'K3-LS20': 'K3-LS20', 'GGA+PW (K3-ALL16)': 'K3-ALL16', 'KIVI (K3-fp32)': 'K3-fp32'}
out = []; dec = {}
for cap in (96, 128):
    ld = load(f'pu_JL_m{cap}_k*.jsonl', [JL])
    if not ld: continue
    acc = lambda d: 100 * np.mean([r['value'] for r in d.values()])
    out.append(f"### cap {cap} MB: joint ladder {acc(ld):.1f} % ({len(ld)} rows), mean n_in+n_gen {np.mean([r['n_in'] + r['n_gen'] for r in ld.values()]):.0f}, hit_cap {100 * np.mean([r['hit_cap'] for r in ld.values()]):.1f} %")
    out.append('| cell | rows | acc % | JL − cell (pt ± SE) | pairs / items | <5K | 5–10K | >=10K (by cell row total length) |\n|---|---|---|---|---|---|---|---|')
    for n, t in CELLS.items():
        c = load(f'pu_{t}_m{cap}_k*.jsonl', DIRS)
        if not c: continue
        tl = lambda x: x['n_in'] + x['n_gen']
        m, se, nk, ni = diff(ld, c); bins = []
        for lo, hi in ((0, 5120), (5120, 10240), (10240, 10**9)):
            r = diff(ld, c, lambda a, b: lo <= tl(b) < hi); bins.append('n/a' if r is None else f'{r[0]:+.1f} ± {r[1]:.1f} (n={r[3]})')
        out.append(f'| {n} | {len(c)} | {acc(c):.1f} | {m:+.1f} ± {se:.1f} | {nk} / {ni} | ' + ' | '.join(bins) + ' |')
        if t == 'K3-ALL16': dec[cap] = (m, se)
    out.append('')
if len(dec) == 2:
    ok = all(m >= 3 and m - 1.96 * se > 0 for m, se in dec.values())
    out.append('JL − GGA+PW: ' + '; '.join(f'cap {c}: {m:+.1f} ± {se:.1f} (LB {m - 1.96 * se:+.1f})' for c, (m, se) in dec.items()))
    out.append(f'DECISION (exploratory): {"CANDIDATE for a method-contest prereg" if ok else "record only"}')
print('\n'.join(out))
