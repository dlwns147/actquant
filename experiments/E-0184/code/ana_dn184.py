"""E-0184 donor follow-up analysis (prereg results/d1/prereg_donor.md). Jobs dn<plan>_00 (plans Wp, Weq, Weq03, Weq46, Weq8, Weq6x), arms R0, RJ (= stopq@0-6, S06), Rall.
Loss(X) = nostop(X,R0) - nostop(Wp,R0); Past(X) = nostop(X,S06) - nostop(Wp,S06); Future = Loss - Past (paired per history); QC capped; QN reported.
usage: ana_dn184.py OUTDIR RESULT.json"""
import json, sys, collections, numpy as np
O = sys.argv[1]; PL = ['Wp', 'Weq', 'Weq03', 'Weq46', 'Weq8', 'Weq6x']
by = collections.defaultdict(lambda: collections.defaultdict(list)); st = {}
for p in PL:
    for l in open(f'{O}/dn{p}_00.jsonl'):
        r = json.loads(l); m = r['meta']; a = {'R0': 'R0', 'RJ': 'S06', 'Rall': 'Rall'}[m['arm']]
        by[m['hid']][(p, a)].append(0. if r['stopped'] else 1.); st[m['hid']] = m['stratum']
rng = np.random.default_rng(0)
def boot(v):
    v = np.asarray(v); b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1); return [round(float(v.mean() * 100), 1), round(float(np.percentile(b, 2.5) * 100), 1), round(float(np.percentile(b, 97.5) * 100), 1), len(v)]
out = {}
for s in ('QC', 'QN'):
    H = [h for h in by if st[h] == s]; mu = lambda h, k: np.mean(by[h][k])
    lvl = {f'{p}/{a}': boot([mu(h, (p, a)) for h in H]) for p in PL for a in ('R0', 'S06', 'Rall')}
    eff = {}
    for p in PL[1:]:
        eff[f'Loss({p})'] = boot([mu(h, (p, 'R0')) - mu(h, ('Wp', 'R0')) for h in H])
        eff[f'Past({p})'] = boot([mu(h, (p, 'S06')) - mu(h, ('Wp', 'S06')) for h in H])
        eff[f'Future({p})'] = boot([(mu(h, (p, 'R0')) - mu(h, ('Wp', 'R0'))) - (mu(h, (p, 'S06')) - mu(h, ('Wp', 'S06'))) for h in H])
    out[s] = dict(level=lvl, effect=eff)
    print(f'== {s} ({len(H)}) nostop %:', {k: v[0] for k, v in lvl.items()})
    for k, v in eff.items(): print(f'   {k:14s} {v[0]:+6.1f} [{v[1]:+6.1f}, {v[2]:+6.1f}]')
json.dump(out, open(sys.argv[2], 'w'), indent=1)
