"""E-0146 ana: d_t = TV between two post-sampler distributions (top-20 sparse), W = 1 - prod(1 - d_t) (log1p sums). usage: ana146.py <tagX> <tagY>  -> json"""
import sys, glob, json, numpy as np
O = '/SSD/actquant_rloop/E-0146/out'
def tv(a, b):
    ia, pa, ib, pb = a['ids'], a['probs'].astype(np.float64), b['ids'], b['probs'].astype(np.float64)
    T = len(ia); d = np.zeros(T)
    for t in range(T):
        m = dict(zip(ia[t].tolist(), pa[t])); n = dict(zip(ib[t].tolist(), pb[t]))
        d[t] = 0.5 * sum(abs(m.get(k, 0.) - n.get(k, 0.)) for k in set(m) | set(n))
    return d
def run(x, y):
    res = {}
    for f in sorted(glob.glob(f'{O}/{x}_*.npz')):
        g = f.replace(f'/{x}_', f'/{y}_')
        try: a, b = np.load(f), np.load(g)
        except FileNotFoundError: continue
        assert (a['gen'] == b['gen']).all()
        d = tv(a, b); W = float(1 - np.exp(np.log1p(-np.minimum(d, 1 - 1e-12)).sum()))
        res[f.split(f'/{x}_')[1][:-4]] = dict(T=len(d), W=W, mean_d=float(d.mean()), median_d=float(np.median(d)), max_d=float(d.max()), frac_gt_1e3=float((d > 1e-3).mean()), sum_d=float(d.sum()),
                                           W_first1024=float(1 - np.exp(np.log1p(-np.minimum(d[:1024], 1 - 1e-12)).sum())), n_exact0=int((d == 0).sum()))
    return res
if __name__ == '__main__':
    r = run(sys.argv[1], sys.argv[2]); Ws = np.array([v['W'] for v in r.values()])
    print(json.dumps(dict(n=len(r), mean_W=float(Ws.mean()) if len(Ws) else None, per=r), indent=1))
