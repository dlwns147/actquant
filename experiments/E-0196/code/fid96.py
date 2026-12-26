"""partner p3: does the replay give what the natural run had? Last 128 history tokens before 32,640, same text: entropy and the sampler's chance of </think> after the penalty, replay - natural, by arm. usage fid96.py OUT SEED"""
import sys, glob, os, json, numpy as np
O, s = sys.argv[1:3]; D = {a: [] for a in 'DSF'}; C = {}
for f in sorted(glob.glob(f'{O}/f{s}_*.tmp.smp.npz')):
    M = {r['rid']: r['meta'] for r in map(json.loads, open(f.replace('.tmp.smp.npz', '.jsonl')))}; z = np.load(f)
    for k in z.files:
        m = M[k]; src = f"{O}/{m['src']}.tmp.smp.npz"; C.setdefault(src, np.load(src)); a, b = C[src][k[2:]], z[k]; w = lambda v: v[(v[:, 0] >= 32512) & (v[:, 0] < 32640)]; a, b = w(a), w(b); assert len(a) == len(b) == 128 and (a[:, 0] == b[:, 0]).all(), (k, len(a), len(b)); D[m['arm']].append([b[:, 5].mean() - a[:, 5].mean(), np.abs(b[:, 5] - a[:, 5]).mean(), 100 * (b[:, -2].sum() - a[:, -2].sum()), a[:, 5].mean(), 100 * a[:, -2].sum()])
rng = np.random.default_rng(0)
for a in D:
    v = np.array(D[a]); q = v[rng.integers(0, len(v), (4000, len(v)))].mean(1); lo, hi = np.percentile(q, [2.5, 97.5], 0); print(a, 'texts', len(v), '| entropy change %+.4f [%+.4f, %+.4f] of %.3f, size %.3f | summed chance of closing x 100 %+.2f [%+.2f, %+.2f] of %.2f' % (v[:, 0].mean(), lo[0], hi[0], v[:, 3].mean(), v[:, 1].mean(), v[:, 2].mean(), lo[2], hi[2], v[:, 4].mean()))
print('END')
