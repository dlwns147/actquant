"""E-0187 step 6d Stage M0 scorer (step6d.md, section AMENDED after review v7). Input: the .npz files of replay187d.py, one per history.
Every head is read at HX1017's own width (code/bits_HX1017.npy; must equal the width in the record). Classes: 2, 3, 4, 6+8 bit, total.
All ratios are ratios of sums over the heads of the class and over histories; CI = 95 % percentile bootstrap over histories (10,000, default_rng(0) per class).
Attribution (engine read timing): share of the read error RR of each part, cancellation = 1 - ||(C+I)'q||^2 / (||C'q||^2 + ||I'q||^2), grids a and b, all / late.
VALID    iff the relative residual sqrt(sum res^2 / sum err^2), summed over heads, is <= 1e-3 in EVERY history and grid.
USABLE   iff VALID, the larger of C and I is the same in grids a and b, and cancellation < 0.5 in both (total, own widths, all writes; point values).
Lazy layouts: rerr (replay187 timing) and rread (engine timing) / HX, and / HXB (HX started from the same boundary encode; diagnostic). Report only, no veto.
usage: score187d0.py DIR OUT.json [--bits code/bits_HX1017.npy] [--n 24]        (--n: fail unless exactly n histories are present)"""
import os, sys, glob, json, argparse
import numpy as np
NB = 10000; CLS = {'2': (2,), '3': (3,), '4': (4,), '6+8': (6, 8), 'total': (2, 3, 4, 6, 8)}; PARTS = ['CC', 'II', 'PP', 'CI', 'CP', 'IP', 'MM']


def draws(nhist): return np.random.default_rng(0).integers(0, nhist, (NB, nhist))


def ci(num, den, f=lambda r: r):
    """num, den per history -> f(sum num / sum den) with bootstrap CI"""
    num, den = np.asarray(num, float), np.asarray(den, float); ix = draws(len(num))
    with np.errstate(all='ignore'): b = f(num[ix].sum(1) / den[ix].sum(1)); m = f(num.sum() / den.sum())
    return dict(m=float(m), lo=float(np.nanpercentile(b, 2.5)), hi=float(np.nanpercentile(b, 97.5)))


def score(files, bits):
    D = []
    for f in files:
        z = np.load(f); w0 = z['w0']; hd = z['heads']; exp = bits.reshape(-1)[hd[:, 0] * 32 + hd[:, 1]]
        assert np.array_equal(w0, exp), f'{f}: recorded widths differ from HX1017'
        ow = np.array([list(z['widths']).index(w) for w in w0]); ih = np.arange(len(w0)); lay = [str(x) for x in z['layouts']]
        D.append(dict(w0=w0, T=int(z['T']), lay=lay, st={k: z[k][ih, :, ow] for k in z.files if z[k].ndim == 3 and not k.startswith('at_')},
                      at={k[3:]: (z[k][ih, :, ow] if z[k].ndim == 3 else z[k][ih, ow]) for k in z.files if k.startswith('at_')}))
    assert all(d['lay'] == D[0]['lay'] for d in D) and all(np.array_equal(d['w0'], D[0]['w0']) for d in D); lay = D[0]['lay']; w0 = D[0]['w0']
    res = dict(n_hist=len(D), n_heads=len(w0), attribution={}, layouts={})
    rr = np.array([[np.sqrt(d['at']['res2'][:, g].sum() / d['at']['err2'].sum()) for g in (0, 1)] for d in D])
    rdr = max(abs(sum(d['at'][p][:, g].sum() for p in PARTS[:6]) / d['at']['RR'][:, g].sum() - 1) for d in D for g in (0, 1))
    res['residual'] = dict(max=float(rr.max()), pooled=[float(np.sqrt(sum(d['at']['res2'][:, g].sum() for d in D) / sum(d['at']['err2'].sum() for d in D))) for g in (0, 1)], read_identity_max=float(rdr))
    for c, ws in CLS.items():
        m = np.isin(w0, ws)
        if not m.any(): continue
        A = {}
        for s in ('', '_late'):
            for g, gn in enumerate('ab'):
                S = {p: np.array([d['at'][p + s][m, g].sum() for d in D]) for p in PARTS + ['RR']}
                o = {p: ci(S[p], S['RR']) for p in PARTS}; o['cancellation'] = ci(S['MM'], S['CC'] + S['II'], lambda r: 1 - r); o['C_over_I'] = ci(S['CC'], S['II'])
                o['larger'] = 'C' if S['CC'].sum() > S['II'].sum() else 'I'; ix = draws(len(D)); o['p_C_larger'] = float((S['CC'][ix].sum(1) > S['II'][ix].sum(1)).mean()); A[gn + s] = o
        for s in ('', '_late'): A['same_larger' + s] = A['a' + s]['larger'] == A['b' + s]['larger']
        res['attribution'][c] = dict(n_heads=int(m.sum()), **A); LO = {}
        for l, L in enumerate(lay):
            g = lambda k, l_=l: np.array([d['st'][k][m, l_].sum() for d in D]); n = np.array([m.sum() * d['T'] for d in D], float); n1 = n - m.sum(); o = {}
            for k in ('rerr', 'rerr_late', 'rread', 'rread_late', 'ferr'):
                for ref in ('HX', 'HXB'):
                    if ref in lay and L != ref: o[f'{k}/{ref}'] = ci(g(k), g(k, lay.index(ref)))
            o.update(chg=ci(g('chg'), n1), small_delta=ci(g('lt'), n), scale_changed=ci(g('sch'), n1), scale_changed_el=ci(g('sch_el'), n1), sp2_over_HX=ci(g('sp2'), g('sp2', lay.index('HX'))))
            k3 = lambda k: 1000 * float(g(k).sum() / n.sum())
            o['per_1000_writes'] = dict(full=1000.0) if L in ('HX', 'HXB') else dict(full_decay=k3('n_decay'), full_zero_scale=k3('n_fullsat'), sat_blocks=k3('n_blk'), writes_with_saturation=k3('n_satw'), head_equiv=k3('re_el'))
            LO[L] = o
        res['layouts'][c] = LO
    t = res['attribution']['total']; v = res['residual']['max'] <= 1e-3; canc = max(t['a']['cancellation']['m'], t['b']['cancellation']['m'])
    res['verdict'] = dict(valid=bool(v), same_larger=bool(t['same_larger']), larger=[t['a']['larger'], t['b']['larger']], max_cancellation=canc,
                          split='INVALID' if not v else ('USABLE' if t['same_larger'] and canc < 0.5 else 'NOT_USABLE'))
    return res


def show(r):
    f = lambda x: f"{x['m']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]"; print(f"histories {r['n_hist']}, heads {r['n_heads']}, residual max {r['residual']['max']:.1e}, read identity {r['residual']['read_identity_max']:.1e}")
    for c, A in r['attribution'].items():
        for g in ('a', 'b', 'a_late', 'b_late'):
            o = A[g]; print(f"{c:>5} grid {g:6s} " + ' '.join(f'{p} {f(o[p])}' for p in PARTS) + f" | cancellation {f(o['cancellation'])} larger {o['larger']}")
    for c, Ls in r['layouts'].items():
        for L, o in Ls.items():
            print(f'{c:>5} {L:6s} ' + ' '.join(f'{k} {f(o[k])}' for k in o if isinstance(o[k], dict) and 'm' in o[k]) + f" | {({k: round(v, 2) for k, v in o['per_1000_writes'].items()})}")
    print('VERDICT', json.dumps(r['verdict']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('dir'); p.add_argument('out'); p.add_argument('--bits', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bits_HX1017.npy')); p.add_argument('--n', type=int, default=0)
    a = p.parse_args(); fs = sorted(x for x in glob.glob(a.dir + '/*.npz') if not x.endswith('.tmp.npz')); assert fs and (not a.n or len(fs) == a.n), f'{len(fs)} histories in {a.dir}, expected {a.n or ">= 1"}'
    r = score(fs, np.load(a.bits)); json.dump(r, open(a.out, 'w'), indent=1); show(r)
