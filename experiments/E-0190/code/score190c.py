"""Scorer of replay190c (E-0190 plan.md, "After BDR in stage 1"; exploratory: no rule, no verdict). DIR = replay190c files, one per history.
STATISTICS, F = sum of a raw sum / sum of another over the heads of a group and the histories:
  read   total read error sum |do|^2                                              arm / HX (the HX column is 1)
  gain   sum <do, o> / sum |o|^2                                                  arm - HX (signed)
  state  sum <E, S> / sum |S|^2, E = accumulated matrix error (queue error out)   arm - HX (signed). The queue error is the same in every arm, so with it in, only the levels change, by 'queue'
  along  sum_reads <do, o>^2 / |o|^2 over sum |do|^2: share of the error along the exact read, sign ignored           arm / HX
  coh    sum_(head, history) (sum_t <do, o>)^2 / sum_t |o|^2 over sum |do|^2: share explained by ONE constant gain per head and history (added: gains of opposite sign in different heads cancel in 'gain', not here)   arm / HX
  p64, p256   persistence: sum_windows |sum do|^2 / sum |do|^2 (1 = independent, W = constant)      arm / HX. Level of the exact read o in the column 'exact o'
GROUPS: width classes, total, no10 = total without the 10 heads with the largest HX read error (summed over histories), and heads = every head counts once, F of each head over the histories first, then
  the geometric mean over heads of arm / HX; for the signed gain and state the plain mean over heads of arm - HX (a geometric mean of a signed number does not exist). HX / exact-o levels there: geometric or plain mean likewise.
QUARTERS q1-q4 for total and heads. p64 needs a window inside the quarter (one per quarter at T = 257); p256 has none. coh inside a quarter uses that quarter's own gain.
CI: 95 % percentile bootstrap over histories (10,000, default_rng(0), the draws of score187d0.ci), paired: the same draw for the arm and HX. Column 'BDR:FLIP' = the same contrast of BDR against FLIP.
--saved DIR190 DIR190B: rread of every arm, head and history against the saved replay190 (HX, RSR-W, FLIP: lam 32, other fold) and replay190b (BDR, eps 0.2) files; fails above --tol.
usage: score190c.py DIR OUT.json [--n 24] [--saved out/replay out/replay_b] [--tol 1e-6]"""
import os, sys, glob, json, argparse
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'E-0187', 'code'))
from score187d0 import CLS, draws
ST = ('read', 'gain', 'state', 'along', 'coh', 'p64', 'p256'); SIGNED = ('gain', 'state'); L = ('HX', 'RSR-W', 'FLIP', 'BDR'); OTH = dict(A='B', B='A')


def load(files):
    D = [dict(np.load(f)) for f in files]; d0 = D[0]; assert len({str(d['rid']) for d in D}) == len(D) and all(np.array_equal(d[k], d0[k]) for d in D for k in ('heads', 'w0', 'arm_layout', 'arm_par', 'T')) and tuple(map(str, d0['arm_layout'])) == L
    for d in D: assert np.allclose(d['dd'].sum(-1), d['rread'], rtol=1e-6) and np.allclose(d['do'].sum(-1), d['do_tot'], rtol=1e-9, atol=1e-12 * float(np.abs(d['do']).sum())), 'quarters do not add up to the total'
    return D


def numden(d, s, q=None):
    """(numerator, denominator) [heads, arms] of one history for quarter q (None: all reads)"""
    c = (lambda x: x.sum(-1)) if q is None else (lambda x: x[..., q]); na = d['dd'].shape[1]; e = lambda x: np.repeat(c(x)[:, None], na, 1)
    if s == 'read': return c(d['dd']), np.ones(d['dd'].shape[:2])
    if s == 'gain': return c(d['do']), e(d['oo'])
    if s == 'state': return c(d['es']) - e(d['qs']), e(d['ss'])
    if s == 'along': return c(d['par']), c(d['dd'])
    if s == 'coh': return c(d['do']) ** 2 / np.maximum(e(d['oo']), 1e-300), c(d['dd'])
    return window(d, 'w', int(s[1:]), q)


def window(d, p, W, q=None):
    if f'{p}{W}_n' not in d: return None
    n, m = d[f'{p}{W}_n'], d[f'{p}{W}_d']; lq = int(d['T']) // 4
    if q is None: return n.sum(-1), m.sum(-1)
    if lq % W: return None
    ix = [w for w in range(n.shape[-1]) if min(w * W // lq, 3) == q]; return n[..., ix].sum(-1), m[..., ix].sum(-1)


def dist(x): return dict(m=float(x[0]), lo=float(np.percentile(x[1:], 2.5)), hi=float(np.percentile(x[1:], 97.5)))


def ratios(N, M, cnt, m, each):
    """F for the point estimate (row 0) and every draw: [1 + B, arms], or [1 + B, heads, arms] with each. N, M [histories, heads, arms]"""
    f = lambda x: np.einsum('bh,hna->bna', cnt, x[:, m], optimize=True) if each else cnt @ x[:, m].sum(1)
    with np.errstate(all='ignore'): return f(N) / f(M)


def contrast(s, F, i, j, each):
    if s in SIGNED: d = F[..., i] - F[..., j]; return dist(d.mean(1) if each else d)
    with np.errstate(all='ignore'): return dist(np.exp(np.log(F[..., i] / F[..., j]).mean(1)) if each else F[..., i] / F[..., j])


def level(s, F, i, each):
    x = F[..., i]
    with np.errstate(all='ignore'): return dist((x.mean(1) if s in SIGNED else np.exp(np.log(x).mean(1))) if each else x)


def score(D):
    w0 = D[0]['w0']; H = len(D); cnt = np.concatenate([np.ones((1, H)), np.stack([np.bincount(x, minlength=H) for x in draws(H)])]).astype(float); hx = sum(d['rread'][:, 0] for d in D); top = np.argsort(-hx)[:10]; no = np.ones(len(w0), bool); no[top] = False
    G = {**{c: np.isin(w0, ws) for c, ws in CLS.items()}, 'no10': no, 'heads': np.ones(len(w0), bool)}; G = {c: m for c, m in G.items() if m.any()}; res = dict(n_hist=H, n_heads=len(w0), T=int(D[0]['T']), top10=D[0]['heads'][top].tolist(), top10_share=float(hx[top].sum() / hx.sum()), stat={})
    def table(s, q, groups):
        nd = [numden(d, s, q) for d in D]
        if nd[0] is None: return None
        N, M = (np.stack([x[i] for x in nd]) for i in (0, 1)); o = {}; ref = [window(d, 'o', int(s[1:]), q) for d in D] if s[0] == 'p' else None
        for c in groups:
            m, each = G[c], c == 'heads'; F = ratios(N, M, cnt, m, each); r = {'HX': level(s, F, 0, each), **{a: contrast(s, F, i, 0, each) for i, a in enumerate(L) if i}, 'BDR:FLIP': contrast(s, F, 3, 2, each)}
            if ref: r['exact o'] = level(s, ratios(*(np.stack([x[i] for x in ref])[..., None] for i in (0, 1)), cnt, m, each), 0, each)
            if s == 'read': r['HX'] = dict(m=1.0, lo=1.0, hi=1.0)
            o[c] = r
        return o
    for s in ST: res['stat'][s] = {'all': table(s, None, G), **{f'q{q + 1}': table(s, q, [c for c in ('total', 'heads') if c in G]) for q in range(4)}}
    res['queue'] = {c: float(sum(d['qs'][m].sum() for d in D) / sum(d['ss'][m].sum() for d in D)) for c, m in G.items() if c != 'heads'}; return res


def saved(D, da, db):
    """largest relative difference of rread per head, and of the sum over heads, against the saved files -> {arm: (per head, summed)}"""
    o = {a: [0.0, 0.0] for a in L}; find = lambda d_: {str(np.load(f)['rid']): f for f in glob.glob(d_ + '/*.npz') if not f.endswith('.tmp.npz')}; A, B = find(da), find(db)
    for d in D:
        r = str(d['rid']); z = {'a': np.load(A[r]), 'b': np.load(B[r])}; own = 'A' if r in set(map(str, z['a']['fit_A'])) else 'B'; assert str(d['basis_fold']) == OTH[own]
        for i, a in enumerate(L):
            y = z['b' if a == 'BDR' else 'a']; pos = {tuple(x): n for n, x in enumerate(y['heads'].tolist())}; h = [pos[tuple(x)] for x in d['heads'].tolist()]
            if a == 'BDR': c = [n for n, (l, e) in enumerate(zip(y['arm_layout'], y['arm_eps'])) if l == a and e == d['arm_par'][i]]
            else: c = [n for n, (l, f, x) in enumerate(zip(y['arm_layout'], y['arm_fold'], y['arm_lam'])) if l == a and (a == 'HX' or (f == OTH[own] and x == d['arm_par'][i]))]
            assert len(c) == 1, (a, c); t = y['rread'][h, c[0]]; x = d['rread'][:, i]; o[a] = [max(o[a][0], float(np.abs(x / t - 1).max())), max(o[a][1], abs(float(x.sum() / t.sum()) - 1))]
    return o


def show(r):
    cols = ('HX', 'RSR-W', 'FLIP', 'BDR', 'BDR:FLIP', 'exact o'); print(f"histories {r['n_hist']}, heads {r['n_heads']}, reads {r['T']}; the 10 largest heads carry {r['top10_share']:.0%} of HX's read error. HX and exact o: level; other columns: ratio, or difference for gain and state")
    for s, t in r['stat'].items():
        k = 1e3 if s in SIGNED else 1; f = lambda x: f"{x['m'] * k:.3g} [{x['lo'] * k:.3g}, {x['hi'] * k:.3g}]"; print(f"\n{s} ({'arm - HX, x 1000' if s in SIGNED else 'arm / HX'})\n{'':>9}" + ''.join(f'{c:>30}' for c in cols[:6 if s[0] == 'p' else 5]))
        for p, g in t.items():
            for c, o in (g or {}).items(): print(f"{c if p == 'all' else p + ' ' + c:>9}" + ''.join(f'{f(o[x]):>30}' for x in cols if x in o))
    print('\nqueue error in the state gain, x 1000 (equal in all arms, not in the state rows):', {c: round(1e3 * x, 3) for c, x in r['queue'].items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('dir'); p.add_argument('out'); p.add_argument('--n', type=int, default=0); p.add_argument('--saved', nargs=2); p.add_argument('--tol', type=float, default=1e-6); a = p.parse_args()
    fs = sorted(x for x in glob.glob(a.dir + '/*.npz') if not x.endswith('.tmp.npz')); assert fs and (not a.n or len(fs) == a.n), f'{len(fs)} histories, expected {a.n or ">= 1"}'; D = load(fs); s = saved(D, *a.saved) if a.saved else None
    if s: print('rread against the saved replays, largest relative difference (per head, summed over heads):', {k: (float(f'{x:.2e}'), float(f'{y:.2e}')) for k, (x, y) in s.items()}); assert max(x[0] for x in s.values()) <= a.tol, 'rread differs from the saved replays'
    r = score(D); r['saved_diff'] = s; json.dump(r, open(a.out, 'w'), indent=1); show(r)
