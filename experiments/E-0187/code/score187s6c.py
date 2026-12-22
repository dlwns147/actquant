"""score187s6c.py OUT_DIR RESULT.json NPREFIX: step 6c scorer (step6c.md; written before any output)."""
import json, glob, sys
import numpy as np
TE = 248069; R = {}
for f in glob.glob(sys.argv[1] + '/s6_c[0-9][0-9].jsonl'):
    for r in map(json.loads, open(f)): new = r['gen'][r['t_b']:]; R[r['group'], r['meta']['prefix'], r['meta']['arm'], r['meta']['s']] = (min(new.index(TE) if TE in new else 4096, 4096), float(TE in new))
px = sorted({k[:2] for k in R}); assert len(px) == int(sys.argv[3]) and len(R) == 8 * len(px), (len(px), len(R)); I = sorted({g for g, _ in px}); A = ('EX', 'SW', 'ST', 'HX')
M = {a: np.array([np.mean([np.mean([R[g, p, a, s] for s in (0, 1)], 0) for g, p in px if g == i], 0) for i in I]) for a in A}; ix = np.random.default_rng(0).integers(0, len(I), (10000, len(I)))
def ci(d): b = d[ix].mean(1); return [round(float(v), 3) for v in (d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5))]
C = dict(TOTAL=('HX', 'EX'), WRITES=('HX', 'ST'), GDN=('ST', 'SW'), KV=('SW', 'EX')); o = dict(n_items=len(I), n_prefix=len(px), arms={a: [float(v) for v in M[a].mean(0).round(3)] for a in A}, contrasts={c: dict(R=ci(M[x][:, 0] - M[y][:, 0]), closed=ci(M[x][:, 1] - M[y][:, 1])) for c, (x, y) in C.items()})
w, g, t = (o['contrasts'][c]['R'] for c in ('WRITES', 'GDN', 'TOTAL'))
o['verdict'] = 'LATE_RESCUE' if w[1] > 0 and w[0] >= 300 else 'STORED_LATE' if g[1] > 0 else 'TEXT' if t[1] > -300 and t[2] < 300 else 'UNRESOLVED'
json.dump(o, open(sys.argv[2], 'w'), indent=1); print(json.dumps(o, indent=1))
