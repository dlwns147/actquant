"""E-0132 p4: K3-S20/S30/LS20 (p3 fresh rows) minus published baselines (K3-fp32 = KIVI3+fp32 state [p3 rows], K3-ALL16 = GGA+PW fp16 state, PK = PM-KVQ progressive + fp32 state),
paired by (item, seed), per-item mean difference, SE over items. usage: ana_p4.py <p3 pu> <p4 pu> <dev static dir> <dev LS dir> <E-0121 grid pu_PK-fp32.jsonl> <p4 acc dir (timing)> [out.md]"""
import json, glob, sys, numpy as np, collections
P3, P4, DS, DL, DPK, T4 = sys.argv[1:7]
def load(D, pat):
    d = {}
    for f in glob.glob(f'{D}/{pat}'):
        for l in open(f):
            r = json.loads(l); d[(r['id'], r['k'])] = r
    return d
def loadpk(cap):
    d = {}
    for l in open(DPK):
        r = json.loads(l)
        if r['M'] == cap * 10**6: d[(r['id'], r['k'])] = r
    return d
def diff(a, b, pre=''):
    it = collections.defaultdict(list)
    for k in set(a) & set(b): it[pre + k[0]].append(a[k]['value'] - b[k]['value'])
    return it
def stat(it):
    m = np.array([np.mean(v) for v in it.values()]); n = len(m)
    return 100 * m.mean(), 100 * m.std(ddof=1) / np.sqrt(n), n
acc = lambda d: 100 * np.mean([r['value'] for r in d.values()]) if d else float('nan')
out = []
for cap in (96, 128):
    fr = {a: load(P3, f'pu_K3-{a}_m{cap}_k*.jsonl') for a in ('S20', 'S30', 'LS20', 'fp32')}
    fr['ALL16'] = load(P4, f'pu_K3-ALL16_m{cap}_k*.jsonl'); fr['PK'] = load(P4, f'pu_PK-fp32_m{cap}_k*.jsonl')
    dev = {a: load(DS, f'pu_K3-{a}_m{cap}_k*.jsonl') for a in ('S20', 'S30', 'fp32')}
    dev['LS20'] = load(DL, f'pu_K3-LS20_m{cap}_k*.jsonl'); dev['PK'] = loadpk(cap); dev['ALL16'] = {}
    out.append(f'### cap {cap} MB\n\n| cell | fresh rows | fresh acc % | dev rows | dev acc % | pooled acc % |\n|---|---|---|---|---|---|')
    for a in ('LS20', 'S20', 'S30', 'fp32', 'ALL16', 'PK'):
        pool = {**{('f',)+k: v for k, v in fr[a].items()}, **{('d',)+k: v for k, v in dev[a].items()}}
        nm = {'fp32': 'K3-fp32 (=KIVI3+fp32 state)', 'ALL16': 'K3-ALL16 (GGA+PW fp16 state)', 'PK': 'PK-fp32 (PM-KVQ)'}.get(a, 'K3-' + a)
        out.append(f'| {nm} | {len(fr[a])} | {acc(fr[a]):.1f} | {len(dev[a])} | {acc(dev[a]):.1f} | {acc(pool):.1f} |')
    out.append('\n| ours − baseline | fresh pt ± SE (items) | pooled pt ± SE (items) |\n|---|---|---|')
    for o in ('S20', 'S30', 'LS20'):
        for b in ('fp32', 'ALL16', 'PK'):
            it = diff(fr[o], fr[b]); f_ = stat(it)
            if dev[o] and dev[b]:
                it2 = dict(it); it2.update(diff(dev[o], dev[b], 'dev|')); p = stat(it2); ps = f'{p[0]:+.1f} ± {p[1]:.1f} ({p[2]} items)'
            else: ps = 'n/a (no dev row for baseline)'
            out.append(f'| K3-{o} − {b} | {f_[0]:+.1f} ± {f_[1]:.1f} ({f_[2]} items) | {ps} |')
    out.append('')
    out.append('bytes (fresh run; fixed = state + codec scratch + conv; ledger_peak = max over rows):\n\n| cell | M B | fixed (state) B | KV budget B | ledger_peak max B | fits M | mean evicted tok/row | cap-hit % |\n|---|---|---|---|---|---|---|---|')
    for a in ('S20', 'S30', 'fp32', 'ALL16', 'PK'):
        tag = 'PK-fp32' if a == 'PK' else f'K3-{a}'
        D = P4 if a in ('ALL16', 'PK') else P3
        rows = list(fr[a].values()); tf = glob.glob(f'{T4 if a in ("ALL16","PK") else P3 + "/../acc3"}/timing_{tag}_m{cap}_k*.jsonl')
        sc = None
        for f in tf:
            for l in open(f): sc = json.loads(l).get('sched')
        pk = max(r.get('ledger_peak') or 0 for r in rows) if rows else 0
        ev = np.mean([max(0, r['n_in'] + r['n_gen'] - r['Bb']) for r in rows]) if rows else float('nan')
        out.append(f'| {tag} | {cap*10**6:,} | {sc["fixed"]:,} | {sc["kv_budget"]:,} | {pk:,} | {"yes" if pk <= cap*10**6 else "NO"} | {ev:,.0f} | {100*np.mean([r["hit_cap"] for r in rows]):.1f} |' if sc else f'| {tag} | {cap*10**6:,} | n/a | n/a | {pk:,} | {"yes" if pk <= cap*10**6 else "NO"} | {ev:,.0f} | {100*np.mean([r["hit_cap"] for r in rows]):.1f} |')
    out.append('')
s = '\n'.join(out); print(s)
if len(sys.argv) > 7: open(sys.argv[7], 'w').write(s + '\n')
