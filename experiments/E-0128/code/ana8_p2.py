"""E-0128 p2 like-for-like fidelity (login node): fast128 variants vs eval128 decode replay (same static map, no cap, same 8 traces).
usage: ana8_p2.py <ref8 dir> <variant dir>... -> Spearman / Kendall / ratio of the mean last512, per-trace correlation."""
import json, glob, os, sys, numpy as np
from scipy.stats import spearmanr, kendalltau
ref = {}
for f in glob.glob(sys.argv[1] + '/*.json'):
    d = json.load(open(f))
    if 'per_item' in d: ref[d['id']] = np.array(d['per_item']['last512'])
print(len(ref), 'reference plans (decode replay, 8 traces)')
out = {}
for vd in sys.argv[2:]:
    fv = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(vd + '/*.json')}
    ids = sorted(set(ref) & set(fv)); r = np.array([ref[i].mean() for i in ids]); v = np.array([np.mean(fv[i]['per_item']) for i in ids]); sec = [fv[i]['sec'] for i in ids]
    pt = [np.corrcoef(ref[i], fv[i]['per_item'])[0, 1] for i in ids]
    # exclude plans whose state is all fp32 for the ratio of "state effect" (kv-only plans)
    d = dict(n=len(ids), spearman=float(spearmanr(r, v)[0]), kendall=float(kendalltau(r, v)[0]), ratio_median=float(np.median(v / r)), ratio_min=float((v / r).min()), ratio_max=float((v / r).max()),
             per_trace_corr_median=float(np.median(pt)), sec_median=float(np.median(sec)), sec_min=float(min(sec)), sec_max=float(max(sec)))
    out[os.path.basename(vd.rstrip('/'))] = d; print(os.path.basename(vd.rstrip('/')), {k: round(x, 4) if isinstance(x, float) else x for k, x in d.items()})
    if len(sys.argv) == 3 or True:
        for i, a, b in zip(ids, r, v): print('   ', i, '%.3e %.3e %.2f' % (a, b, b / a), end=';')
        print()
json.dump(out, open('results/p2/ana8.json', 'w'), indent=1)
# per-cap argmin: plan with min f1 among plans whose total bytes at L = 16K fit the cap (lookup128's rule), ref vs variant
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import enc128 as E
E.set_ring(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reservation.json'))
X = {}
for f in glob.glob(os.environ.get('PLANS8', '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0128/plans_rand') + '/*.json'):
    d = json.load(open(f))
    if 'x' in d: X[d['id']] = np.array(d['x'])
tot = {i: E.total(x, 16384) / 1e6 for i, x in X.items()}
print('plan total MB at 16K:', {i: round(v) for i, v in sorted(tot.items(), key=lambda kv: kv[1])})
for vd in sys.argv[2:]:
    nm = os.path.basename(vd.rstrip('/')); fv = {os.path.basename(f)[:-5]: np.mean(json.load(open(f))['per_item']) for f in glob.glob(vd + '/*.json')}
    ids = [i for i in ref if i in fv and i in tot]; res = {}
    for cap in (110, 130, 140, 150, 160, 170, 210):
        ok = [i for i in ids if tot[i] <= cap]
        if len(ok) >= 2:
            a = min(ok, key=lambda i: ref[i].mean()); b = min(ok, key=lambda i: fv[i]); res[cap] = (len(ok), a, b, a == b, float(fv[a] / fv[b]) if True else 0)
    print(nm, 'argmin per cap (n_feasible, ref, variant, same, f1_variant(ref pick)/f1_variant(var pick)):', res)
    out[nm]['argmin'] = {str(k): list(v) for k, v in res.items()}
json.dump(out, open('results/p2/ana8.json', 'w'), indent=1)
