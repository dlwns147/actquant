"""E-0139 p2 paired JSD differences (swap - BASE) per position; per-trace means and a 512-token block bootstrap."""
import sys, json, numpy as np
D, out = sys.argv[1], sys.argv[2]
Z = {t: np.load(f'{D}/PLAN_{t}_m1000_s128.npz') for t in ('BASE', 'BASE2', 'X1', 'X2')}
lens = Z['BASE']['lens']; rng = np.random.default_rng(0); res = dict(lens=lens.tolist(), base_jsd=None)
shape = Z['BASE']['jsd'].shape
def flat(a): return [a[i, :lens[i]] for i in range(len(lens))] if a.ndim == 2 else np.split(a, np.cumsum(lens)[:-1])
B = flat(Z['BASE']['jsd']); res['base_jsd'] = float(np.mean([x.mean() for x in B]))
for t in ('BASE2', 'X1', 'X2'):
    d = [x - y for x, y in zip(flat(Z[t]['jsd']), B)]
    blocks = [c[k:k + 512].mean() for c in d for k in range(0, len(c), 512)]
    bs = [np.mean(rng.choice(blocks, len(blocks))) for _ in range(4000)]
    res[t] = dict(mean_of_trace_means=float(np.mean([c.mean() for c in d])), per_trace=[float(c.mean()) for c in d], block512_mean=float(np.mean(blocks)),
                  ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], n_blocks=len(blocks), max_abs=float(max(np.abs(c).max() for c in d)))
json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res, indent=1))
