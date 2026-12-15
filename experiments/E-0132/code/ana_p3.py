"""E-0132 p3 analysis: late-switch arms vs static K3 cells, paired by (item, seed), per-item mean difference, SE over items.
usage: python3 ana_p3.py <fresh pu dir> <dev static dir (E-0128 p3e/acc)> <dev LS dir (results/p2)> [out.md]
Pooled = fresh items + dev items (disjoint item sets; dev uses seeds 0-2, fresh seeds 0-1, per-item mean over available paired seeds)."""
import json, glob, sys, numpy as np, collections
F, DS, DL = sys.argv[1:4]
def load(D, pat):
    d = {}
    for f in glob.glob(f'{D}/{pat}'):
        for l in open(f):
            r = json.loads(l); d[(r['id'], r['k'])] = r
    return d
def diff(a, b):
    it = collections.defaultdict(list)
    for k in set(a) & set(b): it[k[0]].append(a[k]['value'] - b[k]['value'])
    return it
def stat(it):
    m = np.array([np.mean(v) for v in it.values()]); n = len(m)
    return 100 * m.mean(), 100 * m.std(ddof=1) / np.sqrt(n), n
acc = lambda d: 100 * np.mean([r['value'] for r in d.values()]) if d else float('nan')
out = []; verdict = {}
ARMS = {96: ['LS20', 'LS30'], 128: ['LS20']}
STAT = ['S20', 'S30', 'fp32']
for cap in (96, 128):
    fr = {a: load(F, f'pu_K3-{a}_m{cap}_k*.jsonl') for a in ARMS[cap] + STAT}
    dev = {a: load(DS, f'pu_K3-{a}_m{cap}_k*.jsonl') for a in STAT}
    dev['LS20'] = load(DL, f'pu_K3-LS20_m{cap}_k*.jsonl')
    # pooled dicts: keys prefixed by set to keep items disjoint
    def pool(a):
        d = dict(fr.get(a, {})); d.update({k: v for k, v in dev.get(a, {}).items()}); return d
    out.append(f'### cap {cap} MB\n')
    out.append('| arm | fresh rows | fresh acc % | dev rows | dev acc % | pooled acc % |\n|---|---|---|---|---|---|')
    for a in ARMS[cap] + STAT:
        out.append(f'| K3-{a} | {len(fr[a])} | {acc(fr[a]):.1f} | {len(dev.get(a, {}))} | {acc(dev.get(a, {})):.1f} | {acc(pool(a)):.1f} |')
    out.append('')
    pooled_stat = {a: acc(pool(a)) for a in STAT}; best = max(pooled_stat, key=pooled_stat.get)
    out.append(f'best static (pooled acc): K3-{best} {pooled_stat[best]:.1f} %\n')
    out.append('| LS arm − cell | fresh pt ± SE (items) | pooled pt ± SE (items) |\n|---|---|---|')
    for ls in ARMS[cap]:
        for c in STAT:
            f_ = stat(diff(fr[ls], fr[c])); itp = diff(fr[ls], fr[c])
            if ls in dev and dev[ls] and dev.get(c):
                for k, v in diff(dev[ls], dev[c]).items(): itp['dev|' + k] = v
                pp = stat(itp); ps = f'{pp[0]:+.1f} ± {pp[1]:.1f} ({pp[2]} items)'
            else:
                pp = None; ps = 'n/a (no dev row)'
            out.append(f'| {ls} − {c} | {f_[0]:+.1f} ± {f_[1]:.1f} ({f_[2]} items) | {ps} |')
            if c == best: verdict[(cap, ls)] = (pp or f_, pp is not None)
    out.append('')
go = True; lines = []
for cap in (96, 128):
    ok = False
    for ls in ARMS[cap]:
        (m, se, n), pooled_ok = verdict[(cap, ls)]
        z = m / se; lines.append(f'cap {cap} {ls} vs best static: {m:+.1f} ± {se:.1f} pt (z={z:.2f}, {"pooled" if pooled_ok else "fresh only"})')
        if z >= 2 and pooled_ok: ok = True
    go &= ok
out.append('Decision inputs: ' + '; '.join(lines))
out.append('**GO prereg method contest**' if go else '**NO GO**')
s = '\n'.join(out); print(s)
if len(sys.argv) > 4: open(sys.argv[4], 'w').write(s + '\n')
