"""E-0190 stage 0 scorer (plan.md, frozen rules). Input: replay190.py .npz files (one per history) and calw190.py's stat0a.npz.
CROSS-FIT: fold f's basis is fitted on fold f. Per layout, lam = argmin of the total rread ratio to HX over the histories OF fold f replayed with basis f (fitting data only); the report uses the histories of
  the OTHER fold with basis f and that lam. FLIP is treated exactly as RSR-W. RAND (only if replayed) has no fitted basis, its lam is still picked on the fitting fold. DIAG has no lam. Both folds are pooled per history.
Ratios = ratios of sums over heads and histories; CI = 95 % percentile bootstrap over histories (10,000, default_rng(0); score187d0.ci). m = inflation of ||E||^2 against HX;
  rho = 1 - ||E^T U||^2 / the same for HX's E in the same U; clip, flip = shares of elements; flip_same = share of codes changed on HX's own states. m and rho are closed loop: they include
  the arm's changed state and scales. m_same, rho_same: the arm's rule on HX's own pre-encode state (every 8th write), the effect of the choice alone. clipE = share of ||E||^2 on elements outside the range.
RULES: PASS iff RSR-W / HX rread (total) CI hi < 0.8 and RSR-W / FLIP CI hi < 1. FAIL iff CI lo > 0.95 or RSR-W / FLIP CI hi >= 1. Else UNRESOLVED. (FLIP at its own picked lam; at RSR-W's lam as a side line.)
WRITES: acc = read error of the accumulated matrix residuals, ind = the same without cross terms between writes (replay190). Reading, from the total CIs against HX: ind CI hi >= 1 and acc CI hi >= 1 -> the direction
  or the greedy choice is at fault; ind hi >= 1 but acc hi < 1 -> the gain comes from cancellation between writes (case added to the two asked for); ind hi < 1 and acc hi >= 1 -> the correlation between writes is the target; both hi < 1 -> both reduced.
0a: mean over heads of the share of the history's future read energy in 8 raw rows / 8 directions fitted on the other fold, CI over histories; 8 of 128 at random = 0.0625.
TOP 10: the 10 heads with the largest HX read error summed over the histories; their share, and the ratios without them.
usage: score190.py DIR OUT.json [--stat0a out/basis/stat0a.npz] [--n 24] [--m0 DIR]    (--m0: compare HX with replay187d's files of the same histories). With one fold only (smoke) no verdict."""
import os, sys, glob, json, argparse
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'E-0187', 'code'))
from score187d0 import ci, CLS, draws
LAYS = ['RSR-W', 'RSR-Q', 'RSR-16', 'FLIP', 'DIAG', 'RAND']; FOLDED = ('RSR-W', 'RSR-Q', 'RSR-16', 'FLIP'); KEYS = ['rread', 'rread_late', 'ferr', 'e2', 'e2U', 'e2U_HX', 'clip', 'flip', 'e2clip', 'e2_s', 'e2U_s', 'e2U_HX_s', 'flip_s', 'acc', 'acc_late', 'ind', 'ind_late', 'rdec', 'que']


def load(files):
    D = []
    for f in files:
        z = np.load(f); fit = {x: set(map(str, z['fit_' + x])) for x in 'AB'}; r = str(z['rid']); assert not fit['A'] & fit['B'] and (r in fit['A']) != (r in fit['B']), f'{f}: fold membership'
        D.append(dict(rid=r, own='A' if r in fit['A'] else 'B', w0=z['w0'], heads=z['heads'], T=int(z['T']), no=int(z['n_open']), st={k: z[k] for k in KEYS}, fit=fit, arm={(str(l), str(o), float(x)): n for n, (l, o, x) in enumerate(zip(z['arm_layout'], z['arm_fold'], z['arm_lam']))}))
    d0 = D[0]; assert len({d['rid'] for d in D}) == len(D) and all(np.array_equal(d['w0'], d0['w0']) and np.array_equal(d['heads'], d0['heads']) and d['fit'] == d0['fit'] and d['arm'] == d0['arm'] for d in D); return D


def key(L, f, lam): return (L, '-', 0.0) if L in ('HX', 'DIAG') else (L, '-' if L == 'RAND' else f, lam)
def val(d, k, a, m): return float(d['st'][k][m, d['arm'][a]].sum())


def pick(D, L, f):
    """lam with the lowest total rread on fold f's own histories with fold f's basis"""
    if L == 'DIAG': return 0.0
    H = [d for d in D if d['own'] == f]; ls = sorted({a[2] for a in D[0]['arm'] if a[0] == L}); al = slice(None); return min(ls, key=lambda l: sum(val(d, 'rread', key(L, f, l), al) for d in H))


def score(D):
    w0 = D[0]['w0']; oth = dict(A='B', B='A'); LAYS = [L for L in globals()['LAYS'] if any(a[0] == L for a in D[0]['arm'])]; two = len({d['own'] for d in D}) == 2; hx = ('HX', '-', 0.0); tot = sum(d['st']['rread'][:, d['arm'][hx]] for d in D); top = np.argsort(-tot)[:10]; no = np.ones(len(w0), bool); no[top] = False
    M = {**{c: np.isin(w0, ws) for c, ws in CLS.items()}, 'total_without_top10': no}; M = {c: m for c, m in M.items() if m.any()}; res = dict(n_hist=len(D), n_heads=len(w0), folds={x: sorted(d['rid'] for d in D if d['own'] == x) for x in 'AB'})
    R = lambda ks, ka, kd, m, kk=None: ci([val(d, ks, ka(d), m) for d in D], [val(d, kk or ks, kd(d), m) for d in D])
    def block(A, m):
        """A: history -> arm key; every ratio against HX"""
        H = lambda d: hx; n = [m.sum() * d['T'] for d in D]
        o = {k: R(k, A, H, m) for k in ('rread', 'rread_late', 'ferr')}; o['m'] = R('e2', A, H, m); o['rho'] = ci([val(d, 'e2U', A(d), m) for d in D], [val(d, 'e2U_HX', A(d), m) for d in D], lambda r: 1 - r)
        o['m_same'] = R('e2_s', A, H, m); o['rho_same'] = ci([val(d, 'e2U_s', A(d), m) for d in D], [val(d, 'e2U_HX_s', A(d), m) for d in D], lambda r: 1 - r); o['clipE'] = R('e2clip', A, A, m, 'e2')
        o['clip'], o['flip'] = (ci([val(d, k, A(d), m) for d in D], n) for k in ('clip', 'flip')); o['flip_same'] = ci([val(d, 'flip_s', A(d), m) for d in D], [m.sum() * d['no'] for d in D]); return o
    tracked = lambda a: np.isfinite(D[0]['st']['acc'][0, D[0]['arm'][a]])
    def writes(A, m):
        o = {k + '/HX': R(k, A, lambda d: hx, m) for k in ('acc', 'acc_late', 'ind', 'ind_late')}; o.update({'acc/ind' + s: R('acc' + s, A, A, m, 'ind' + s) for s in ('', '_late')}); o['queue/rread'] = R('que', A, A, m, 'rread'); return o
    res['writes_HX'] = {c: {k: x for k, x in writes(lambda d: hx, m).items() if not k.endswith('/HX')} for c, m in M.items()}
    res['decomposition_max_rel'] = {k: float(max(np.abs(f_(d['st']['rdec']) / f_(d['st']['rread']) - 1)[[n for a, n in d['arm'].items() if tracked(a)]].max() for d in D)) for k, f_ in (('pooled over heads', lambda x: x.sum(0)),)}
    res['writes_grid'] = {f'{L} lam {l:g}': {c: writes(lambda d: key(L, oth[d['own']], l), m) for c, m in M.items()} for L in FOLDED if L in LAYS for l in sorted({a[2] for a in D[0]['arm'] if a[0] == L}) if tracked(key(L, 'A', l))}
    res['grid'] = {f'{L} lam {l:g}': {w: {c: block(lambda d: key(L, oth[d['own']] if w == 'out_of_fold' else d['own'], l), M[c]) for c in M if c in ('2', 'total')} for w in (('out_of_fold', 'in_fold') if L in FOLDED else ('out_of_fold',))}
                   for L in LAYS for l in ([0.0] if L == 'DIAG' else sorted({a[2] for a in D[0]['arm'] if a[0] == L}))}
    res['clipE_HX'] = {c: R('e2clip', lambda d: hx, lambda d: hx, m, 'e2') for c, m in M.items()}; res['clip_HX'] = {c: ci([val(d, 'clip', hx, m) for d in D], [m.sum() * d['T'] for d in D]) for c, m in M.items()}
    res['top10'] = dict(heads=[dict(head=[int(x) for x in D[0]['heads'][i]], width=int(w0[i]), share=float(tot[i] / tot.sum())) for i in top], share_HX=ci([val(d, 'rread', hx, top) for d in D], [val(d, 'rread', hx, slice(None)) for d in D]))
    if not two: res['verdict'] = 'NONE (one fold only: smoke)'; return res
    lam = {L: {f: pick(D, L, f) for f in 'AB'} for L in LAYS}; res['lam'] = lam; arm = {L: (lambda d, L=L: key(L, oth[d['own']], lam[L][oth[d['own']]])) for L in LAYS}
    res['layouts'] = {c: {L: block(arm[L], m) for L in LAYS} for c, m in M.items()}; rl = lambda d: key('FLIP', oth[d['own']], lam['RSR-W'][oth[d['own']]])
    res['RSR-W/FLIP'] = {c: R('rread', arm['RSR-W'], arm['FLIP'], m) for c, m in M.items()}; res['RSR-W/FLIP same lam'] = {c: R('rread', arm['RSR-W'], rl, m) for c, m in M.items()}
    res['top10']['share'] = {L: ci([val(d, 'rread', arm[L](d), top) for d in D], [val(d, 'rread', arm[L](d), slice(None)) for d in D]) for L in LAYS}
    res['verdict'] = verdict(res['layouts']['total']['RSR-W']['rread'], res['RSR-W/FLIP']['total'])
    res['writes'] = {L: {c: writes(arm[L], m) for c, m in M.items()} for L in FOLDED if L in LAYS and all(tracked(key(L, f, lam[L][f])) for f in 'AB')}; res['reading'] = {L: reading(w['total']) for L, w in res['writes'].items()}; return res


def reading(w):
    if not w['ind/HX']['hi'] < 1 and w['acc/HX']['hi'] < 1: return 'accumulated error reduced although independent-write error is NOT (CI hi >= 1): the gain comes from cancellation between writes'
    if not w['ind/HX']['hi'] < 1: return 'independent-write error NOT reduced (CI hi >= 1): the direction or the greedy choice is at fault'
    return 'independent-write error reduced, accumulated NOT (CI hi >= 1): the correlation between writes is the target' if not w['acc/HX']['hi'] < 1 else 'independent-write and accumulated error both reduced'


def verdict(r, x): return 'FAIL' if r['lo'] > 0.95 or not x['hi'] < 1 else ('PASS' if r['hi'] < 0.8 else 'UNRESOLVED')


def score0a(z):
    w0 = z['w0']; mean = lambda x: ci(x, np.ones(len(x))); o = {}
    for c, ws in CLS.items():
        m = np.isin(w0, ws)
        if m.any(): o[c] = {k: mean(z[k][:, m].mean(1)) for k in ('raw_W', 'dir_W', 'dir_Q', 'raw_own', 'dir_own', 'tail')}; o[c]['raw/dir'] = ci(z['raw_W'][:, m].mean(1), z['dir_W'][:, m].mean(1))
    return o


def parity(D, m0):
    """largest relative difference per head of HX's own-width sums against replay187d's file of the same history"""
    o = {}
    for d in D:
        f = glob.glob(f'{m0}/{d["rid"].replace("_R0", "")}.npz')
        if not f: continue
        z = np.load(f[0]); p = {tuple(x): n for n, x in enumerate(z['heads'].tolist())}; ih = np.array([p[tuple(x)] for x in d['heads'].tolist()]); ow = np.array([list(z['widths']).index(w) for w in d['w0']]); h = [str(x) for x in z['layouts']].index('HX'); i = d['arm'][('HX', '-', 0.0)]
        o[d['rid']] = {k: float(np.abs(d['st'][k][:, i] / z[k2][ih, h, ow] - 1).max()) for k, k2 in (('rread', 'rread'), ('ferr', 'ferr'), ('e2', 'e2c'))}
    return o


def show(r):
    f = lambda x: f"{x['m']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]"; print(f"histories {r['n_hist']}, heads {r['n_heads']}, folds {({k: len(v) for k, v in r['folds'].items()})}; HX clip share", {c: round(x['m'], 4) for c, x in r['clip_HX'].items()}, 'clip share of ||E||^2', {c: round(x['m'], 3) for c, x in r['clipE_HX'].items()})
    line = lambda o: ' '.join(f'{k} {f(o[k])}' for k in ('rread', 'rread_late', 'ferr', 'm', 'rho', 'm_same', 'rho_same', 'clip', 'clipE', 'flip', 'flip_same'))
    for n, w in r['grid'].items():
        for k, cs in w.items():
            for c, o in cs.items(): print(f'GRID {n:15s} {k:11s} {c:>5} {line(o)}')
    if 'stat0a' in r:
        for c, o in r['stat0a'].items(): print(f'0a {c:>5} ' + ' '.join(f'{k} {f(o[k])}' for k in o))
    t = r['top10']; print('TOP10 HX share', f(t['share_HX']), [(*h['head'], h['width'], round(h['share'], 3)) for h in t['heads']], {L: f(x) for L, x in t.get('share', {}).items()})
    for c, Ls in r.get('layouts', {}).items():
        for L, o in Ls.items(): print(f'{c:>19} {L:6s} {line(o)}')
        print(f"{c:>19} RSR-W/FLIP {f(r['RSR-W/FLIP'][c])}  at RSR-W's lam {f(r['RSR-W/FLIP same lam'][c])}")
    wl = lambda o: ' '.join(f'{k} {f(x)}' for k, x in o.items())
    for c, o in r['writes_HX'].items(): print(f'WRITES HX {c:>19} {wl(o)}')
    for t_, w in [*r['writes_grid'].items(), *((L + ' picked lam', w) for L, w in r.get('writes', {}).items())]:
        for c, o in w.items(): print(f'WRITES {t_:17s} {c:>19} {wl(o)}')
    print('accumulated + queue against rread, largest relative difference', r['decomposition_max_rel']); print('READING', r.get('reading', 'NONE (one fold only)'))
    if 'parity_m0' in r: print('HX against replay187d, largest relative difference per head:', r['parity_m0'])
    print('LAM', r.get('lam')); print('VERDICT', r['verdict'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('dir'); p.add_argument('out'); p.add_argument('--stat0a', default=''); p.add_argument('--n', type=int, default=0); p.add_argument('--m0', default=''); a = p.parse_args()
    fs = sorted(x for x in glob.glob(a.dir + '/*.npz') if not x.endswith('.tmp.npz')); assert fs and (not a.n or len(fs) == a.n), f'{len(fs)} histories in {a.dir}, expected {a.n or ">= 1"}'
    D = load(fs); r = score(D)
    if a.stat0a: r['stat0a'] = score0a(np.load(a.stat0a))
    if a.m0: r['parity_m0'] = parity(D, a.m0)
    json.dump(r, open(a.out, 'w'), indent=1); show(r)
