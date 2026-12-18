"""Per-token JSD between two top-20/top-p distributions (sparse, union support) -> array [T]. Distributions are the post-sampler ones logged by run152."""
import numpy as np
def jsd(ids_a, p_a, ids_b, p_b):
    T = ids_a.shape[0]; out = np.zeros(T)
    for t in range(T):
        d = {}
        for i, p in zip(ids_a[t], p_a[t]): d[int(i)] = [d.get(int(i), [0, 0])[0] + float(p), 0]
        for i, p in zip(ids_b[t], p_b[t]):
            e = d.setdefault(int(i), [0, 0]); e[1] += float(p)
        a = np.array([v[0] for v in d.values()]); b = np.array([v[1] for v in d.values()]); m = (a + b) / 2
        def kl(x, y):
            k = x > 0; return float((x[k] * np.log(x[k] / y[k])).sum())
        out[t] = 0.5 * kl(a, m) + 0.5 * kl(b, m)
    return out
def load(tag, w, root='/SSD/actquant_rloop/E-0152/out'):
    z = np.load(f'{root}/{tag}/d{w:02d}.npz'); return z['ids'], z['probs']
