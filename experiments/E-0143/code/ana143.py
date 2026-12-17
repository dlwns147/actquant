"""E-0143 p1 stage-1 analysis. Regions (fixed partitions on token-start features): G0 all; G1 phase t mod 8; G2 phase x p quartile x d quartile x sign q;
G3 G2 x queue-ratio quartile x row-scale-range quartile. Blocks P = 8, 16 (aligned, non-overlapping; features at block start): B0 all; B2 p x d x sign q; B3 B2 x queue x scale.
A region counts if it holds >= MIN members (tokens 30, blocks 10). Width = observed max - min of l (tokens) or L/P (blocks); observed range is a lower bound
on any certified interval over the same region. usage: python ana143.py rec.npz out.json"""
import sys, json
import numpy as np

LAM = {4096: 5.62155e-4, 16384: 1.40539e-4}
d = np.load(sys.argv[1]); T = d['a'].shape[0]
quart = lambda x, n=4: np.searchsorted(np.quantile(x, np.arange(1, n) / n), x, side='right')


def regions(keys, val, nmin):
    _, inv = np.unique(np.stack(keys, 1), axis=0, return_inverse=True); inv = inv.ravel()
    n = np.bincount(inv); hi = np.full(n.size, -np.inf); lo = np.full(n.size, np.inf)
    np.maximum.at(hi, inv, val); np.minimum.at(lo, inv, val)
    ok = n >= nmin; w = (hi - lo)[ok]
    if not ok.any(): return dict(regions=0)
    return dict(regions=int(ok.sum()), covered=float(n[ok].sum() / n.sum()), w_min=float(w.min()), w_med=float(np.median(w)), w_max=float(w.max()),
                narrow_4096=int((w < LAM[4096]).sum()), narrow_16384=int((w < LAM[16384]).sum()))


out = {}
for b in d['widths']:
    for i, h in enumerate(d['heads']):
        g = lambda f: d[f'{f}_{b}'][:, i]
        lr = np.log(g('X') / g('S')); lr0 = np.log(d[f'r0_{b}'][i]); l = lr - np.log(g('Xp') / g('Sp'))
        ph = np.arange(T) % 8; p, dd, qs = quart(g('p')), quart(g('d')), (g('q') > 0).astype(int); qu, sc = quart(g('queue')), quart(g('rr_range'))
        u = np.sqrt(g('J2')) / g('Y'); J = np.sqrt(g('J2'))
        cell = dict(r0=float(d[f'r0_{b}'][i]), e0=float(d[f'e0_{b}'][i]), R_T=float(max(np.exp(lr.max()), d[f'r0_{b}'][i])), r_end=float(np.exp(lr[-1])),
                    alpha=float(d['a'][:, i].max()), Jmax=float(J.max()), smin=float(g('S').min()), l_std=float(l.std()), l_min=float(l.min()), l_max=float(l.max()),
                    u_med=float(np.median(u)), mean_l=float(l.mean()), identity=float(np.abs((lr[-1] - lr0) - l.sum())))
        cell['rival_R_bound'] = float(1 + (cell['alpha'] ** T * cell['e0'] + cell['Jmax'] * (1 - cell['alpha'] ** T) / (1 - cell['alpha'])) / cell['smin'])
        cell['token'] = {n: regions(k, l, 30) for n, k in (('G0', [ph * 0]), ('G1', [ph]), ('G2', [ph, p, dd, qs]), ('G3', [ph, p, dd, qs, qu, sc]))}
        full = np.concatenate([[lr0], lr])
        for P in (8, 16):
            st = np.arange(0, T - P + 1, P); L = (full[st + P] - full[st]) / P; z = st * 0
            cell[f'block{P}'] = {n: regions(k, L, 10) for n, k in (('B0', [z]), ('B2', [p[st], dd[st], qs[st]]), ('B3', [p[st], dd[st], qs[st], qu[st], sc[st]]))}
        Yn = g('Y') ** 2
        cell['radial'] = {f: dict(mean=float((g('YJ_' + f) / Yn).mean()), absmean=float(np.abs(g('YJ_' + f) / Yn).mean())) for f in ('G', 'P', 'N', 'num')}
        cell['radial_u2'] = float((0.5 * u ** 2).mean())
        out[f'h{h}_w{b}'] = cell
json.dump(out, open(sys.argv[2], 'w'), indent=1)
for k, c in out.items():
    print(k, 'R_T %.3f rival %.0f mean_l %.2e id %.1e' % (c['R_T'], c['rival_R_bound'], c['mean_l'], c['identity']))
    for s in ('token', 'block8', 'block16'):
        for n, r in c[s].items():
            print('   ', s, n, {a: (float('%.3g' % v) if isinstance(v, float) else v) for a, v in r.items()})
    print('    radial', {f: ('%.1e' % v['mean'], '%.1e' % v['absmean']) for f, v in c['radial'].items()})
