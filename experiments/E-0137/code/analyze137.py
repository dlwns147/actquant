"""E-0137 stage-1 analyzer. usage: python analyze137.py --items <items.json> --d "<pu files>" --g "<pu files>" --dargs "K3 DK93 20004192" --gargs "K3 JG20 19998304" --reservation <reservation.json> --nseeds 4 --out verdict_record.json [--perunit per_unit.jsonl]
Run where sched121 is importable (gs15 aqrl_main, env128a). Mean peak per row = state_bytes + EX + QRING + KV(n_in+n_gen) from sched121 (cummax), as ana_p12.py.
Decision (prereg): memory qualifies = D peak <= 96 MB and G peak >= D peak - 3 MB; accept if qualifies and one-sided 95% lower bound of mean paired D-G > 0; defeat if qualifies and upper bound <= 0; else unconfirmed (not_qualified if memory fails).
Bootstrap: within-stratum (bin) resampling of items, 10000 draws, seed 137; estimate = pooled item mean of (D - G), each item = mean over seeds."""
import json, sys, os, argparse
os.environ['E111_LSTAR'] = '0'
import numpy as np
p = argparse.ArgumentParser()
for a in ('items', 'd', 'g', 'dargs', 'gargs', 'reservation', 'out'): p.add_argument('--' + a, required=True)
p.add_argument('--nseeds', type=int, default=4); p.add_argument('--perunit', default=''); p.add_argument('--boot', type=int, default=10000)
A = p.parse_args()
import sched121 as S
MODEL = json.load(open(A.reservation))['model']; EX = S.S118.SCR + S.S118.CONV
def peakfn(args):
    kv, _, sb = args.split(); fx = int(sb) + EX; s = S.Sched(MODEL, kv, 'X', 1e9, fixed=fx)
    cm = np.maximum.accumulate(np.array([s.kvL(128 * k) for k in range(1, 140)], float) + fx + S.QRING)
    return lambda L: cm[-(-L // 128) - 1] / 1e6
items = {x['id']: x for x in json.load(open(A.items))}
def load(files, args, arm):
    pk = peakfn(args); rows = {}
    for f in files.split(','):
        for l in open(f):
            r = json.loads(l)
            if r['id'] in items: rows.setdefault(r['id'], {})[r['k']] = dict(v=r['value'], peak=pk(r['n_in'] + r['n_gen']), n_gen=r['n_gen'], cap=bool(r['hit_cap']), arm=arm)
    return rows
D = load(A.d, A.dargs, 'D'); G = load(A.g, A.gargs, 'G')
ok = sorted(i for i in items if i in D and i in G and len(D[i]) == A.nseeds and len(G[i]) == A.nseeds)
miss = sorted(set(items) - set(ok))
bins = ['2-4K', '4-8K', '8-12K', '12-16K']
im = lambda R, i: float(np.mean([x['v'] for x in R[i].values()])) * 100
d = {i: im(D, i) - im(G, i) for i in ok}; bin_of = {i: items[i]['bin'] for i in ok}
est = float(np.mean(list(d.values())))
rng = np.random.default_rng(137); groups = [np.array([d[i] for i in ok if bin_of[i] == b]) for b in bins if any(bin_of[i] == b for i in ok)]
n = sum(len(g) for g in groups)
bs = np.zeros(A.boot)
for t in range(A.boot): bs[t] = sum(g[rng.integers(0, len(g), len(g))].sum() for g in groups) / n
lo, hi = float(np.percentile(bs, 5)), float(np.percentile(bs, 95))
allrows = lambda R: [x for i in ok for x in R[i].values()]
pkD = float(np.mean([x['peak'] for x in allrows(D)])) if ok else float('nan'); pkG = float(np.mean([x['peak'] for x in allrows(G)])) if ok else float('nan')
qual = bool(ok) and pkD <= 96 and pkG >= pkD - 3
complete = len(miss) == 0
verdict = 'incomplete' if not complete else ('not_qualified' if not qual else ('accept' if lo > 0 else ('defeat' if hi <= 0 else 'unconfirmed')))
rec = dict(n_items=len(ok), n_missing=len(miss), missing_ids=miss[:20], nseeds=A.nseeds, mean_diff_pt=est, se_boot=float(bs.std()), lower95_onesided=lo, upper95_onesided=hi, peak_D_MB=pkD, peak_G_MB=pkG,
           memory_qualifies=qual, verdict=verdict, per_stratum={}, per_arm={})
for b in bins:
    ii = [i for i in ok if bin_of[i] == b]
    if ii: rec['per_stratum'][b] = dict(n=len(ii), accD=float(np.mean([im(D, i) for i in ii])), accG=float(np.mean([im(G, i) for i in ii])), diff=float(np.mean([d[i] for i in ii])))
for nm, R in (('D', D), ('G', G)):
    rr = allrows(R)
    if rr: rec['per_arm'][nm] = dict(acc=float(np.mean([x['v'] for x in rr])) * 100, cap_hits=int(sum(x['cap'] for x in rr)), rows=len(rr), mean_n_gen=float(np.mean([x['n_gen'] for x in rr])), mean_peak_MB=float(np.mean([x['peak'] for x in rr])),
                                    per_bin={b: dict(acc=float(np.mean([x['v'] for i in ok if bin_of[i] == b for x in R[i].values()])) * 100, cap_hits=int(sum(x['cap'] for i in ok if bin_of[i] == b for x in R[i].values())), mean_n_gen=float(np.mean([x['n_gen'] for i in ok if bin_of[i] == b for x in R[i].values()]))) for b in bins if any(bin_of[i] == b for i in ok)})
json.dump(rec, open(A.out, 'w'), indent=1); print(json.dumps(rec, indent=1))
if A.perunit:
    with open(A.perunit, 'w') as f:
        for nm, R in (('D', D), ('G', G)):
            for i in ok:
                f.write(json.dumps(dict(metric='acc_pt', group=nm, unit=i, value=im(R, i), by=dict(arm=nm, bin=bin_of[i], budget='93MB'), split='eval')) + '\n')
        for i in ok: f.write(json.dumps(dict(metric='diff_pt', group='D-G', unit=i, value=d[i], by=dict(arm='D-G', bin=bin_of[i], budget='93MB'), split='eval')) + '\n')
