"""E-0184 paired free full-cap analysis (prereg_conf.md / prereg_emu_v2.md). nostop = free full-cap row not stopped (ana1_184 definition).
Per history: mean over K seeds per arm; effect = paired difference vs the base arm (R0 for Q histories, H0 for F; also vs extra bases);
bootstrap over histories (10,000, seed 0), 95 % percentile CI. usage: ana_conf184.py 'out/conf_*.jsonl' OUT.json"""
import json, sys, glob, collections, numpy as np
rows = [json.loads(l) for f in sorted(glob.glob(sys.argv[1])) for l in open(f)]
by = collections.defaultdict(lambda: collections.defaultdict(list)); side = {}
for r in rows:
    m = r['meta']
    if m.get('row') != 'free' or r['n_end'] != 16384: continue
    sd = 'F' if m['stratum'] == 'FH' else 'Q'                              # side keyed with the history (a non-benchmark prompt carries both sides)
    by[(sd, m['hid'])][m['arm']].append(0.0 if r['stopped'] else 1.0); side[(sd, m['hid'])] = sd
rng = np.random.default_rng(0); out = {}
def boot(v):
    v = np.asarray(v); b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1); return [float(v.mean() * 100), float(np.percentile(b, 2.5) * 100), float(np.percentile(b, 97.5) * 100), len(v)]
for s, base in (('Q', 'R0'), ('F', 'H0')):
    H = [h for h in by if side[h] == s]
    arms = sorted({a for h in H for a in by[h]})
    lvl = {a: boot([np.mean(by[h][a]) for h in H if a in by[h]]) for a in arms}
    eff = {}
    for a in arms:
        if a == base: continue
        hh = [h for h in H if a in by[h] and base in by[h]]
        eff[f'{a}-{base}'] = boot([np.mean(by[h][a]) - np.mean(by[h][base]) for h in hh])
    for x, y in (('EN', 'R0' if s == 'Q' else 'H5'), ('EQ', 'EN'), ('EH', 'EN'), ('ED', 'EN')):
        hh = [h for h in H if x in by[h] and y in by[h]]
        if hh: eff[f'{x}-{y}'] = boot([np.mean(by[h][x]) - np.mean(by[h][y]) for h in hh])
    out[s] = dict(level=lvl, effect=eff, n_hist=len(H))
    print(f'== {s} ({len(H)} histories) nostop level %:', {a: round(v[0], 1) for a, v in lvl.items()})
    for k, v in eff.items(): print(f'   {k:10s} {v[0]:+6.1f} [{v[1]:+6.1f}, {v[2]:+6.1f}] n={v[3]}')
json.dump(out, open(sys.argv[2], 'w'), indent=1)
