"""E-0184 D1 non-benchmark analysis (prereg results/d1/prereg_d1nb.md): rescue X = nostop(HX R0) - nostop(X), paired per prompt, bootstrap over prompts.
usage: ana_d1nb184.py OUTDIR RESULT.json"""
import json, sys, glob, collections, numpy as np
O = sys.argv[1]; by = collections.defaultdict(dict); kind = {}
for f in sorted(glob.glob(f'{O}/d1nbHX_0*.jsonl')):
    for l in open(f): r = json.loads(l); m = r['meta']; by[m['hid']][m['arm']] = 0. if r['stopped'] else 1.; kind[m['hid']] = m['task']
for w in ('Wp', 'Wc', 'Weq'):
    for l in open(f'{O}/d1nb{w}_00.jsonl'): r = json.loads(l); m = r['meta']; by[m['hid']][w] = 0. if r['stopped'] else 1.
rng = np.random.default_rng(0)
def boot(v):
    v = np.asarray(v); b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1); return [round(float(v.mean() * 100), 1), round(float(np.percentile(b, 2.5) * 100), 1), round(float(np.percentile(b, 97.5) * 100), 1), len(v)]
out = {}
for sub in ('all', 'math', 'struct'):
    H = [h for h in by if sub == 'all' or kind[h] == sub]
    out[sub] = dict(level={a: boot([by[h][a] for h in H]) for a in ('R0', 'Rall', 'RJ', 'Wp', 'Wc', 'Weq')},
                    rescue={a: boot([by[h]['R0'] - by[h][a] for h in H]) for a in ('Rall', 'RJ', 'Wp', 'Wc', 'Weq')})
    print(sub, 'nostop', {a: v[0] for a, v in out[sub]['level'].items()}); [print(f'   rescue {a:5s} {v[0]:+6.1f} [{v[1]:+6.1f}, {v[2]:+6.1f}] n={v[3]}') for a, v in out[sub]['rescue'].items()]
json.dump(out, open(sys.argv[2], 'w'), indent=1)
