"""E-0055 registered fixtures for code/verdict.py (prereg 'Fixture tests before the run'). Must all pass before the run.
    python3 -u code/test_fixtures.py [--B 2000] > results/fixtures.txt
Synthetic paired records: FP16 real scores put gold at 0 and every other label at -8 (+ tiny noise), except planted
rivals at a small margin; arms K (knapsack) and S (s0le) start as copies of FP16 (real and content-free) and get
planted semantic-class shifts (through each item's label permutation) or literal-label shifts. Permutations are
cyclic (perm[i, k] = (k + i) mod L: balanced label <-> class) unless stated."""
import argparse, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verdict as V

ap = argparse.ArgumentParser(); ap.add_argument('--B', type=int, default=10000); A = ap.parse_args()


def base(n, L=6, seed=0, gold_class=None):
    r = np.random.default_rng(seed)
    perm = (np.arange(L)[None, :] + np.arange(n)[:, None]) % L
    gc = r.integers(0, L, n) if gold_class is None else gold_class
    gold = perm[np.arange(n), gc]
    RF = -8.0 + 0.01 * r.standard_normal((n, L)); RF[np.arange(n), gold] = 0.0
    CF = r.standard_normal((n, L))
    return dict(perm=perm, gc=gc, gold=gold, R={'F': RF}, C={'F': CF}, rng=r, L=L, n=n)


def finish(t, name):
    for a in 'KS':
        t['R'].setdefault(a, t['R']['F'].copy()); t['C'].setdefault(a, t['C']['F'].copy())
    return dict(name=name, R=t['R'], C=t['C'], perm=t['perm'], gold=t['gold'])


def lab(t, i, k):                                            # label of class k in item i
    return t['perm'][i, k]


def sem(X, t, k, v, rows=None):                              # add v to class k's label (all rows or a subset)
    rows = np.arange(t['n']) if rows is None else np.asarray(rows)
    X[rows, t['perm'][rows, k]] += v


def pick(t, cond, m):
    idx = [i for i in range(t['n']) if cond(i)]
    return idx[:m]


def show(name, res, ok):
    p, lo, hi = res['point'], res['lower'], res['upper']
    print(f"{'PASS' if ok else 'FAIL'} {name}: verdict {res['verdict']} passed={res['passed']} gap_raw={p['gap_raw']:.0f} "
          + ' '.join(f"f_{c}={p['f'][c]:.3f}[{lo['f'][c]:.3f},{hi['f'][c]:.3f}] d_{c}={p['d'][c]:.3f}[{lo['d'][c]:.3f},{hi['d'][c]:.3f}]" for c in V.CORR),
          flush=True)
    return ok


results = []

# 3. planted constant semantic-class shift on s0le -> WIN, semantic
def fx_semantic():
    ts = []
    for s in range(2):
        t = base(180, seed=s); vul = pick(t, lambda i: t['gc'][i] != 0, 45)
        for i in vul: t['R']['F'][i, lab(t, i, 0)] = -t['rng'].uniform(0.5, 2.5)
        t['R']['S'] = t['R']['F'].copy(); t['C']['S'] = t['C']['F'].copy()
        sem(t['R']['S'], t, 0, 3.0); sem(t['C']['S'], t, 0, 3.0)
        ts.append(finish(t, f'sem{s}'))
    r = V.analyze(ts, B=A.B)
    return show('semantic shift on s0le -> WIN (S)', r, r['verdict'] == 'WIN' and 'S' in r['passed'])

# 4. planted literal-label '0' shift under balanced permutations -> WIN, literal; f_S near 0
def fx_literal():
    ts = []
    for s in range(2):
        t = base(180, seed=10 + s); vul = pick(t, lambda i: t['gold'][i] != 0, 45)
        for i in vul: t['R']['F'][i, 0] = -t['rng'].uniform(0.5, 2.5)
        t['R']['S'] = t['R']['F'].copy(); t['C']['S'] = t['C']['F'].copy()
        t['R']['S'][:, 0] += 3.0; t['C']['S'][:, 0] += 3.0
        ts.append(finish(t, f'lit{s}'))
    r = V.analyze(ts, B=A.B)
    return show("literal '0' shift, balanced perms -> WIN (L), f_S ~ 0", r,
                r['verdict'] == 'WIN' and 'L' in r['passed'] and abs(r['point']['f']['S']) < 0.15)

# 5. semantic + literal shifts that only jointly flip the margins -> WIN via J, f_S = f_L = 0
def fx_joint():
    ts = []
    for s in range(2):
        t = base(180, seed=20 + s)
        vul = pick(t, lambda i: t['gc'][i] != 0 and t['gold'][i] != 0 and lab(t, i, 0) != 0, 40)
        for i in vul:
            m = t['rng'].uniform(0.5, 2.5); t['R']['F'][i, lab(t, i, 0)] = -m; t['R']['F'][i, 0] = -m
        t['R']['S'] = t['R']['F'].copy(); t['C']['S'] = t['C']['F'].copy()
        for X in (t['R']['S'], t['C']['S']):
            sem(X, t, 0, 3.0); X[:, 0] += 3.0
        ts.append(finish(t, f'joint{s}'))
    r = V.analyze(ts, B=A.B)
    return show('semantic + literal, only jointly -> WIN via J, f_S = f_L = 0', r,
                r['verdict'] == 'WIN' and r['passed'] == ['J'] and abs(r['point']['f']['S']) < 1e-9 and abs(r['point']['f']['L']) < 1e-9)

# 1. straddling interval -> HOLD
def fx_straddle():
    ts = []
    for s in range(2):
        t = base(120, seed=30 + s); nz = [i for i in range(t['n']) if t['gc'][i] != 0]
        Q, P = nz[:10], nz[10:30]
        for i in Q: t['R']['F'][i, lab(t, i, 0)] = -t['rng'].uniform(0.5, 2.5)
        t['R']['S'] = t['R']['F'].copy(); t['C']['S'] = t['C']['F'].copy()
        sem(t['R']['S'], t, 0, 3.0); sem(t['C']['S'], t, 0, 3.0)
        t['R']['S'][P, t['gold'][P]] -= 9.0                   # prompt-specific s0le errors
        ts.append(finish(t, f'str{s}'))
    r = V.analyze(ts, B=A.B)
    return show('straddling interval -> HOLD', r, r['verdict'] == 'HOLD' and r['lower']['f']['S'] < 0.3 < r['upper']['f']['S'])

# 2. raw net 19 -> HOLD (precondition), although the planted shift is fully removable
def fx_net19():
    ts = []
    for s, k in ((0, 10), (1, 9)):
        t = base(120, seed=40 + s); vul = pick(t, lambda i: t['gc'][i] != 0, k)
        for i in vul: t['R']['F'][i, lab(t, i, 0)] = -t['rng'].uniform(0.5, 2.5)
        t['R']['S'] = t['R']['F'].copy(); t['C']['S'] = t['C']['F'].copy()
        sem(t['R']['S'], t, 0, 3.0); sem(t['C']['S'], t, 0, 3.0)
        ts.append(finish(t, f'n19_{s}'))
    r = V.analyze(ts, B=A.B)
    return show('raw net 19 -> HOLD (precondition)', r, r['point']['gap_raw'] == 19 and r['verdict'] == 'HOLD' and r['reason'].startswith('precondition'))

# 6. review_5 overshoot: the correction pushes the knapsack past FP16's ordering -> d = 0
def fx_overshoot():
    ts = []
    for s in range(2):
        gc = np.random.default_rng(50 + s).integers(0, 6, 180); t = base(180, seed=50 + s, gold_class=gc)
        vul = [i for i in range(t['n']) if t['gc'][i] == 0]
        for i in vul: t['R']['F'][i, lab(t, i, 1)] = -t['rng'].uniform(0.3, 1.4)
        t['R']['K'] = t['R']['F'].copy(); t['C']['K'] = t['C']['F'].copy(); t['R']['S'] = t['R']['F'].copy()
        sem(t['R']['K'], t, 0, 2.0); sem(t['C']['K'], t, 0, 3.5); sem(t['R']['S'], t, 0, -2.0)
        ts.append(finish(t, f'ovs{s}'))
    r = V.analyze(ts, B=A.B)
    return show("review_5 overshoot -> d = 0, not WIN", r, r['verdict'] != 'WIN' and abs(r['point']['d']['S']) < 1e-9 and r['point']['f']['S'] > 0.5)

# 7. review_4 wrong-arm: the offset moves the knapsack away from FP16, s0le errors untouched -> d ~ 0, not WIN
def fx_wrong_arm():
    ts = []
    for s in range(2):
        t = base(180, seed=60 + s)
        g0 = [i for i in range(t['n']) if t['gc'][i] == 0][:25]; P = [i for i in range(t['n']) if t['gc'][i] != 0][:25]
        for i in g0: t['R']['F'][i, lab(t, i, 1)] = -t['rng'].uniform(0.5, 2.5)
        t['R']['S'] = t['R']['F'].copy(); t['R']['S'][P, t['gold'][P]] -= 9.0
        t['C']['K'] = t['C']['F'].copy(); sem(t['C']['K'], t, 0, 3.0)
        ts.append(finish(t, f'wa{s}'))
    r = V.analyze(ts, B=A.B)
    return show("review_4 wrong-arm -> d ~ 0, not WIN", r, r['verdict'] != 'WIN' and max(abs(r['point']['d'][c]) for c in V.CORR) < 0.05)

# 8. review_4 partial semantic: f_S ~ 0.34 straddling, J restores none (net) -> HOLD, not KILL
def fx_partial():
    ts = []
    for s in range(2):
        t = base(150, seed=70 + s)
        Q = pick(t, lambda i: t['gc'][i] != 0 and lab(t, i, 0) != 0 and t['gold'][i] != 0, 17)
        R_ = [i for i in range(t['n']) if i not in Q and t['gold'][i] != 0 and t['gc'][i] != 0 and np.argsort(t['perm'][i])[0] != 0][:17]
        P = [i for i in range(t['n']) if i not in Q and i not in R_ and t['gc'][i] != 0 and t['gold'][i] != 0][:33]
        for i in Q: t['R']['F'][i, lab(t, i, 0)] = -t['rng'].uniform(0.5, 2.5)
        for i in R_: t['R']['F'][i, 0] = -t['rng'].uniform(0.5, 2.5)
        t['R']['S'] = t['R']['F'].copy(); t['C']['S'] = t['C']['F'].copy()
        sem(t['R']['S'], t, 0, 3.0); sem(t['C']['S'], t, 0, 3.0); t['C']['S'][:, 0] -= 3.0   # semantic shift + spurious literal cf term
        t['R']['S'][P, t['gold'][P]] -= 9.0
        ts.append(finish(t, f'part{s}'))
    r = V.analyze(ts, B=A.B)
    return show('review_4 partial semantic -> HOLD, not KILL', r,
                r['verdict'] == 'HOLD' and abs(r['point']['f']['S'] - 0.34) < 0.03 and r['lower']['f']['S'] < 0.3 < r['upper']['f']['S']
                and abs(r['point']['f']['J']) < 0.05)

# 9. review_3 new discordance: gap closed by new s0le wins on tied questions, originals untouched -> f high, d ~ 0
def fx_new_disc():
    ts = []
    for s in range(2):
        t = base(180, seed=80 + s); nz = [i for i in range(t['n']) if t['gc'][i] != 0]
        T, P = nz[:20], nz[20:40]
        for i in T: t['R']['F'][i, lab(t, i, 0)] = -t['rng'].uniform(0.5, 2.5)
        t['R']['S'] = t['R']['F'].copy(); t['C']['S'] = t['C']['F'].copy()
        sem(t['R']['S'], t, 0, 3.0); sem(t['C']['S'], t, 0, 3.0); t['R']['S'][P, t['gold'][P]] -= 9.0
        t['R']['K'] = t['R']['F'].copy(); t['R']['K'][T, t['gold'][T]] -= 9.0
        ts.append(finish(t, f'nd{s}'))
    r = V.analyze(ts, B=A.B)
    return show('review_3 new discordance -> f high, d ~ 0, not WIN', r,
                r['verdict'] != 'WIN' and r['point']['f']['S'] > 0.8 and abs(r['point']['d']['S']) < 1e-9)

# 10. review_2 common bias: FP16 and s0le share the bias, the knapsack differs -> f ~ 0, not WIN
def fx_common_bias():
    ts = []
    for s in range(2):
        t = base(180, seed=90 + s); vul = pick(t, lambda i: t['gc'][i] != 0, 45)
        for i in vul: t['R']['F'][i, lab(t, i, 0)] = -t['rng'].uniform(0.5, 2.5)
        t['R']['K'] = t['R']['F'].copy()                     # knapsack real: no bias
        sem(t['R']['F'], t, 0, 3.0); sem(t['C']['F'], t, 0, 3.0)
        t['R']['S'] = t['R']['F'].copy(); t['C']['S'] = t['C']['F'].copy(); t['C']['K'] = t['C']['F'].copy()
        ts.append(finish(t, f'cb{s}'))
    r = V.analyze(ts, B=A.B); _, rep = V.reported(ts)
    print(f"     (reported full-offset calibration f_vs_raw: full_S {rep['full_S']['f_vs_raw']:.3f}, full_L {rep['full_L']['f_vs_raw']:.3f})")
    return show('review_2 common bias -> f ~ 0, not WIN', r, r['verdict'] != 'WIN' and max(abs(r['point']['f'][c]) for c in V.CORR) < 0.05)

# 11. offset whose refit SE exceeds the margins -> wide interval, not WIN
def fx_noisy():
    ts = []
    for s in range(4):
        t = base(150, seed=100 + s); vul = pick(t, lambda i: t['gc'][i] != 0, 15)
        for i in vul: t['R']['F'][i, lab(t, i, 0)] = -t['rng'].uniform(2.0, 2.9)
        t['R']['S'] = t['R']['F'].copy(); t['C']['S'] = t['C']['F'].copy()
        sem(t['R']['S'], t, 0, 3.0); sem(t['C']['S'], t, 0, 3.0); t['C']['S'] += 25.0 * t['rng'].standard_normal((t['n'], t['L']))
        ts.append(finish(t, f'nz{s}'))
    r = V.analyze(ts, B=A.B)
    return show('refit SE exceeds margins -> wide interval, not WIN', r,
                r['verdict'] != 'WIN' and (r['upper']['f']['S'] - r['lower']['f']['S']) > 0.5)

# 0. LOO joint fit = exact least squares (direct check of the backfitting against numpy lstsq on one held-out item)
def fx_joint_exact():
    r = np.random.default_rng(7); n, L = 40, 5
    perm = np.array([r.permutation(L) for _ in range(n)]); cls = np.argsort(perm, 1)
    D = V.centre(r.standard_normal((n, L))); w = r.integers(0, 3, n).astype(float); w[3] = 2
    fit, nit = V.loo_joint(D, perm, cls, w)
    i = 3; X = []; y = []; ww = []
    for j in range(n):
        if j == i or w[j] == 0: continue
        for l in range(L):
            x = np.zeros(2 * L); x[cls[j, l]] = 1; x[L + l] = 1; X.append(x); y.append(D[j, l]); ww.append(w[j])
    X, y, ww = np.array(X), np.array(y), np.sqrt(np.array(ww))
    th = np.linalg.lstsq(X * ww[:, None], y * ww, rcond=None)[0]
    ref = np.array([th[cls[i, l]] + th[L + l] for l in range(L)])
    err = np.max(np.abs((fit[i] - fit[i].mean()) - (ref - ref.mean())))
    ok = err < 1e-8
    print(f"{'PASS' if ok else 'FAIL'} LOO joint backfit = lstsq (max |diff| {err:.2e}, {nit} iterations)")
    return ok

# 12. launch_1 boundary: raw gap 20, 14 remaining after correction (f = d = 6/20 exactly) -> lower bound 0.3 is not > 0.3
def fx_boundary():
    n = 20; ones, zeros = np.ones(n, int), np.zeros(n, int)
    cor_K = ones.copy(); cor_K[14:] = 0                      # correction turns 6 K-only questions into ties
    st = {'raw': {'K': ones, 'S': zeros}, 'cor': {c: {'K': cor_K, 'S': zeros} for c in V.CORR},
          'cred': {c: {'K': cor_K, 'S': zeros} for c in V.CORR}}
    real = V.task_stats
    V.task_stats = lambda t, w, detail=False: st
    try:
        p, _ = V.pooled([None], [np.ones(n)])
    finally:
        V.task_stats = real
    b = {'f': dict(p['f']), 'd': dict(p['d'])}               # lower = upper = the point value (degenerate interval)
    v, passed, why = V.decide(p['gap_raw'], b, b)
    ok = (p['gap_raw'] == 20 and all(p['f'][c] == 0.3 and p['d'][c] == 0.3 for c in V.CORR) and v != 'WIN'
          and (1 - 14 / 20) > 0.3)                           # the old formula would have passed the strict gate
    print(f"{'PASS' if ok else 'FAIL'} lower bound exactly 6/20 -> not WIN: gap_raw={p['gap_raw']:.0f} f={p['f']} d={p['d']} "
          f"verdict {v} ({why}); old 1-14/20 = {1 - 14 / 20!r}", flush=True)
    return ok


# known answer: constant added to one label's real AND content-free score leaves the per-item calibrated prediction
# unchanged and moves the raw one (prereg sanity b; same identity checked on real scores in code/smoke_check.py)
ok_all = [fx_joint_exact(), fx_boundary()]
for fx in (fx_semantic, fx_literal, fx_joint, fx_straddle, fx_net19, fx_overshoot, fx_wrong_arm, fx_partial, fx_new_disc,
           fx_common_bias, fx_noisy):
    ok_all.append(fx())
print(f"fixtures: {sum(ok_all)}/{len(ok_all)} passed (B={A.B})")
sys.exit(0 if all(ok_all) else 1)
