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
