"""E-0147 p2 analysis. tv(a,b) per step on post-sampler top-20 sparse dists; payload-differs flag per step = any K3 group coded at or before this step (all layers) whose md5 differs from plan A's."""
import json, numpy as np
O = '/SSD/actquant_rloop/E-0147/out'
def ld(tag, w): return np.load(f'{O}/{tag}/w{w:02d}.npz')
def tv(a, b):
    ia, pa, ib, pb = a['ids'], a['probs'].astype(np.float64), b['ids'], b['probs'].astype(np.float64); d = np.zeros(len(ia))
    for t in range(len(ia)):
        m = dict(zip(ia[t].tolist(), pa[t])); n = dict(zip(ib[t].tolist(), pb[t])); d[t] = 0.5 * sum(abs(m.get(k, 0.) - n.get(k, 0.)) for k in set(m) | set(n))
    return d
def differs(x, y, P, T):
    hx, hy = json.loads(str(x['hashes'])), json.loads(str(y['hashes'])); assert hx.keys() == hy.keys()
    fl = np.zeros(T, bool); first = None
    for k, (h, cs) in hx.items():
        if h != hy[k][0]:
            st = 0 if cs < 0 else cs - P          # step index of the logged dist whose forward first reads it (position cs = P + i)
            fl[st:] = True
    return fl
def ndiff(x, y): hx, hy = json.loads(str(x['hashes'])), json.loads(str(y['hashes'])); return sum(h != hy[k][0] for k, (h, _) in hx.items()), len(hx)
