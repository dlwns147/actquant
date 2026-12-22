"""E-0190 BDR control scorer. DIR = replay190 files (HX, RSR-W), DIRB = replay190b files of the same histories (paired by record id; HX must agree between the two).
eps_B is picked like RSR's lam (an arm that overflowed counts as infinite error): argmin of total rread on the histories of one fold, reported on the other fold. RSR-W: basis and lam from the other fold, exactly as score190. Ratios of sums over heads and
histories, 95 % percentile bootstrap over histories (10,000, default_rng(0); score187d0.ci). Classes, total, and total without the 10 heads with the largest HX read error.
SPLIT (as cross190): d_ind, d_cross of (arm - HX) over HX's accumulated matrix read error, for RSR-W and the tracked BDR layouts. No verdict: no rule was frozen for this control.
usage: score190b.py DIR DIRB OUT.json [--n 24]     With one fold only: the eps grid against HX, no picks."""
import os, sys, glob, json, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score190 as S
from score190 import ci, val, CLS
HX = ('HX', '-', 0.0); MK = ('rread', 'rread_late', 'ferr', 'e2', 'clip', 'flip', 'acc', 'acc_late', 'ind', 'ind_late'); LB = ('BDR', 'BDR-R', 'BDR-N')


def merge(D, files):
    """append the arms of replay190b's files to the loaded replay190 histories, keys (layout, 'b', eps); returns the largest relative HX difference between the two runs"""
    B = {str(z['rid']): z for z in map(np.load, files)}; assert len(B) == len(files) and set(B) == {d['rid'] for d in D}, 'the two directories hold different histories'; df = 0.0
    for d in D:
        z = B[d['rid']]; assert np.array_equal(z['heads'], d['heads']) and np.array_equal(z['w0'], d['w0']) and int(z['T']) == d['T']; n0 = d['st']['rread'].shape[1]; i = [str(x) for x in z['arm_layout']].index('HX')
        df = max(df, *(float(np.abs(z[k][:, i] / d['st'][k][:, d['arm'][HX]] - 1).max()) for k in ('rread', 'ferr', 'e2'))); d['st'] = {**{k: np.concatenate([d['st'][k], z[k]], 1) for k in MK}, 'rev': np.concatenate([np.zeros((len(z['w0']), n0)), z['rev']], 1)}
        d['arm'] = {**d['arm'], **{(str(l), 'b', float(e)): n0 + n for n, (l, e) in enumerate(zip(z['arm_layout'], z['arm_eps']))}}
    return df


def score(D):
    w0 = D[0]['w0']; oth = dict(A='B', B='A'); al = slice(None); tot = sum(d['st']['rread'][:, d['arm'][HX]] for d in D); no = np.ones(len(w0), bool); no[np.argsort(-tot)[:10]] = False
    M = {**{c: np.isin(w0, ws) for c, ws in CLS.items()}, 'total_without_top10': no}; M = {c: m for c, m in M.items() if m.any()}; eps = sorted({a[2] for a in D[0]['arm'] if a[0] == 'BDR'}); hx = lambda d: HX; hn = lambda d: ('HXN', 'b', float('inf'))
    R = lambda k, a, b, m, k2=None: ci([val(d, k, a(d), m) for d in D], [val(d, k2 or k, b(d), m) for d in D])
    def block(A, m, own=True):
        n = [m.sum() * d['T'] for d in D]; o = {k: R(k, A, hx, m) for k in ('rread', 'rread_late', 'ferr')}; o['m'] = R('e2', A, hx, m); o.update({k: ci([val(d, k, A(d), m) for d in D], n) for k in (('clip', 'flip', 'rev') if own else ('clip', 'flip'))}); return o
    res = dict(n_hist=len(D), n_heads=len(w0), HXN={c: block(hn, m) for c, m in M.items()}, grid={f'{L} eps {e:g}': {c: block(lambda d: (L, 'b', e), M[c]) for c in M if c in ('2', 'total')} for L in LB for e in eps})
    if len({d['own'] for d in D}) < 2: return res
    pk = {L: {f: min(eps, key=lambda e: np.nan_to_num(sum(val(d, 'rread', (L, 'b', e), al) for d in D if d['own'] == f), nan=np.inf)) for f in 'AB'} for L in LB}; lam = {f: S.pick(D, 'RSR-W', f) for f in 'AB'}; res.update(eps=pk, lam=lam)
    arm = {**{L: (lambda d, L=L: (L, 'b', pk[L][oth[d['own']]])) for L in LB}, 'RSR-W': lambda d: S.key('RSR-W', oth[d['own']], lam[oth[d['own']]])}; res['layouts'] = {c: {L: block(A, m, L != 'RSR-W') for L, A in arm.items()} for c, m in M.items()}
    res['RSR-W over'] = {c: {L: R('rread', arm['RSR-W'], arm[L], m) for L in LB} for c, m in M.items()}; res['BDR-N/HXN'] = {c: R('rread', arm['BDR-N'], hn, m) for c, m in M.items()}; res['split'] = {}
    for L, A in arm.items():
        if not all(np.isfinite(val(d, 'acc', A(d), al)) for d in D): continue
        res['split'][L] = {}
        for c, m in M.items():
            g = lambda k, a: np.array([val(d, k, a(d), m) for d in D]); den = g('acc', hx); di, da = g('ind', A) - g('ind', hx), g('acc', A) - g('acc', hx); res['split'][L][c] = dict(d_ind=ci(di, den), d_cross=ci(da - di, den), d_acc=ci(da, den))
    return res


def show(r):
    f = lambda x: f"{x['m']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]"; l = lambda o: ' '.join(f'{k} {f(x)}' for k, x in o.items()); print(f"histories {r['n_hist']}, heads {r['n_heads']}")
    for n, cs in r['grid'].items():
        for c, o in cs.items(): print(f'GRID {n:14s} {c:>5} {l(o)}')
    for c, o in r['HXN'].items(): print(f'{c:>19} HXN    {l(o)}')
    for c, Ls in r.get('layouts', {}).items():
        for L, o in Ls.items(): print(f'{c:>19} {L:6s} {l(o)}')
        print(f"{c:>19} RSR-W over: {l(r['RSR-W over'][c])} | BDR-N/HXN {f(r['BDR-N/HXN'][c])}")
    for L, cs in r.get('split', {}).items():
        for c, o in cs.items(): print(f'SPLIT {L:6s} - HX {c:>19} {l(o)}')
    print('EPS', r.get('eps', 'no picks (one fold only)'), 'LAM', r.get('lam')); print('HX, largest relative difference between the two runs:', r.get('hx_diff'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('dir'); p.add_argument('dirb'); p.add_argument('out'); p.add_argument('--n', type=int, default=0); a = p.parse_args(); ls = lambda d: sorted(x for x in glob.glob(d + '/*.npz') if not x.endswith('.tmp.npz'))
    fa, fb = ls(a.dir), ls(a.dirb); assert fa and (not a.n or len(fa) == len(fb) == a.n), (len(fa), len(fb)); D = S.load(fa); df = merge(D, fb); r = score(D); r['hx_diff'] = df; json.dump(r, open(a.out, 'w'), indent=1); show(r); assert df < 1e-6, 'HX differs between the two runs: not paired'
