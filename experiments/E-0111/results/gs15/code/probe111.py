"""E-0111 exec_2 precision probe on exec_1's finished arms (K3S5, K2, LS; same runner, seeds 64000 + idx + k, k 0 / 1): per item, seed-averaged
LS - best static (chosen on the full sample, and per bootstrap draw), whole-item bootstrap; SE per bin, and the SE projected to n items as SE * sqrt(n_obs / n).
  python probe111.py <per_unit.jsonl> <raw rows dir> [n_target ...]"""
import collections, glob, json, sys
import numpy as np
U = [json.loads(l) for l in open(sys.argv[1])]; a0 = {}
for f in glob.glob(f'{sys.argv[2]}/*.jsonl'):
    for l in open(f):
        r = json.loads(l); a0[r['id']] = r['a0_n']
v = collections.defaultdict(dict)
for u in U: v[(u['arm'], u['id'])][u['k']] = u['value']
arms = ['K3S5', 'K2', 'LS']; ids = sorted({u['id'] for u in U})
def rd(name, sel):
    it = [i for i in ids if sel(i) and all(len(v.get((a, i), {})) == 2 for a in arms)]
    Y = np.array([[np.mean(list(v[(a, i)].values())) for i in it] for a in arms]); n = len(it)
    rng = np.random.default_rng(111); dr = []
    for _ in range(4000):
        ix = rng.integers(0, n, n); m = Y[:, ix].mean(1); dr.append(m[2] - max(m[0], m[1]))
    m = Y.mean(1); se = float(np.std(dr, ddof=1))
    out = dict(read=name, n=n, means=dict(zip(arms, m.round(4).tolist())), point=float(m[2] - max(m[0], m[1])), se=se,
               lo=float(np.percentile(dr, 2.5)), hi=float(np.percentile(dr, 97.5)),
               proj={int(t): dict(se=se * (n / int(t)) ** .5, half=1.96 * se * (n / int(t)) ** .5) for t in sys.argv[3:]})
    print(json.dumps(out))
ism = lambda i: i.startswith('math|'); isz = lambda i: i.startswith('zebra|')
rd('math_8_16', lambda i: ism(i) and 8192 <= a0[i] < 16384)
rd('math_4_16', lambda i: ism(i) and 4096 <= a0[i] < 16384)
rd('zebra_4_16', lambda i: isz(i) and 4096 <= a0[i] < 16384)
rd('pooled_4_16', lambda i: 4096 <= a0[i] < 16384)
rd('math_lt8', lambda i: ism(i) and a0[i] < 8192)
