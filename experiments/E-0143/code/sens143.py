"""sensitivity of the stage-1 stop: smaller minimum occupancy, and the narrowest run of consecutive tokens / blocks (time windows, not an ex-ante region)."""
import sys, json
import numpy as np
d = np.load(sys.argv[1]); T = d['a'].shape[0]; LAM = 5.62155e-4
quart = lambda x, n=4: np.searchsorted(np.quantile(x, np.arange(1, n) / n), x, side='right')
out = {}
for b in d['widths']:
    for i, h in enumerate(d['heads']):
        g = lambda f: d[f'{f}_{b}'][:, i]
        lr = np.log(g('X') / g('S')); l = lr - np.log(g('Xp') / g('Sp')); full = np.concatenate([[np.log(d[f'r0_{b}'][i])], lr])
        keys = [np.arange(T) % 8, quart(g('p')), quart(g('d')), (g('q') > 0).astype(int), quart(g('queue')), quart(g('rr_range'))]
        c = {}
        for name, ks, val, ns in [('tok', keys, l, (2, 5, 10, 30))] + [(f'b{P}', [k[np.arange(0, T - P + 1, P)] for k in keys[1:]],
                                  (full[np.arange(0, T - P + 1, P) + P] - full[np.arange(0, T - P + 1, P)]) / P, (2, 5, 10)) for P in (8, 16)]:
            _, inv = np.unique(np.stack(ks, 1), axis=0, return_inverse=True); inv = inv.ravel(); n = np.bincount(inv)
            hi = np.full(n.size, -np.inf); lo = -hi; np.maximum.at(hi, inv, val); np.minimum.at(lo, inv, val); w = hi - lo
            c[name] = {m: (int((n >= m).sum()), int(((w < LAM) & (n >= m)).sum()), float(n[(w < LAM) & (n >= m)].sum() / n.sum())) for m in ns}
            win = np.lib.stride_tricks.sliding_window_view(val, 30 if name == 'tok' else 10)
            c[name]['min_time_window'] = float((win.max(1) - win.min(1)).min())
        out[f'h{h}_w{b}'] = c
json.dump(out, open(sys.argv[2], 'w'), indent=1)
for k, v in out.items(): print(k, v)
