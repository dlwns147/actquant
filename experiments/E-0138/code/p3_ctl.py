"""p3 controls (CPU): (1) same within-layer test between split halves of one matrix, (2) Farkas certificate and size of the
best-multiplier violation for the layer totals."""
import json, sys, time, numpy as np
from scipy.optimize import linprog
mode = sys.argv.pop(1); src = open('code/p3.py').read(); exec(src.split("tot = {k:")[0]); exec("def total_dp" + src.split("def total_dp")[1].split("def solve")[0])
tot = {k: np.array([sum(units[j] for j in P[k][l]) for l in range(L)]) for k in 'AC'}
def mat(X, l): return X[l * H:(l + 1) * H]
def within(X, Y, t0):
    """gap under Y of the X-conditional optimum, per layer at totals t0"""
    g = []; nd = []
    for l in range(L):
        a = layer_dp(mat(X, l), mat(Y, l)); b = layer_dp(mat(Y, l), mat(X, l)); t = t0[l]; ba = trace(a[3], t)
        g.append(float(cost(Y, l, ba) / b[0][t] - 1)); nd.append(int((ba != trace(b[3], t)).sum()))
    return g, nd

if mode == 'within':
    out = dict(within={})
    pairs = dict(A_vs_C=(M['A'], M['C']), C_vs_A=(M['C'], M['A']), Ahalf_a_vs_b=tuple(half['A']), Ahalf_b_vs_a=tuple(half['A'][::-1]),
                 Chalf_a_vs_b=tuple(half['C']), Chalf_b_vs_a=tuple(half['C'][::-1]), A_vs_Arerun=(M['A'], load('A_wt2')))
    for n, (X, Y) in pairs.items():
        for k in 'AC':
            g, nd = within(X, Y, tot[k]); o = dict(gap=g, ndiff=nd, layers_no_common=int(sum(x > 1e-10 for x in g)), median_gap=float(np.median(g)), max_gap=max(g), heads_differ=int(sum(nd)))
            out['within'][f'{n}@{k}totals'] = o; print(n, k, {q: v for q, v in o.items() if q not in ('gap', 'ndiff')}, flush=True)
    json.dump(out, open('results/probes/p3_ctl_within.json', 'w'), indent=1); sys.exit()
tables = lambda X: [layer_dp(mat(X, l), mat(X, l))[0] for l in range(L)]
def best_mult(Fk, t0):
    """min over m>=0 of the relative excess of t0 over the DP optimum (cutting planes; base-normalised)"""
    base = np.array([Fk[l][t0[l]] for l in range(L)]); ub = 1.; cuts = []; t_start = time.time(); low = 0.
    # variables y_l = m_l * base_l (simplex), s = min over alternatives of m.(alt - base)
    for it in range(1500):
        if cuts:
            R = np.array(cuts) / base; r = linprog(np.r_[np.zeros(L), -1], A_ub=np.c_[-R, np.ones(len(R))], b_ub=np.zeros(len(R)),
                                                  A_eq=[np.r_[np.ones(L), 0]], b_eq=[1], bounds=[(0, 1)] * L + [(-1, 0)], method='highs')
            y, s = r.x[:L], r.x[L]
        else: y, s = base / base.sum(), 0.
        m = y / base; ts, best = total_dp(Fk, m); excess = 1 - best      # m.base = 1
        low = max(low, -s); ub = min(ub, excess) if it else excess
        if ub <= low + 1e-7 or time.time() - t_start > 480: break
        cuts.append(np.array([Fk[l][ts[l]] for l in range(L)]) - base)
    R = np.array(cuts) / base if cuts else None; cert = None
    if cuts and low > 1e-9:   # Farkas: lambda>=0, sum 1, sum lambda*d <= -delta in every layer
        r = linprog(np.r_[np.zeros(len(R)), -1], A_ub=np.c_[R.T, np.ones(L)], b_ub=np.zeros(L), A_eq=[np.r_[np.ones(len(R)), 0]], b_eq=[1],
                    bounds=[(0, None)] * len(R) + [(None, None)], method='highs')
        lam = r.x[:-1]; cert = dict(max_component=float((lam @ R).max()), n_alternatives=int((lam > 1e-12).sum()))
    return dict(violation_lower_bound=float(-s), upper=float(ub), converged=bool(ub <= low + 1e-7), iterations=it, n_zero_m=int((y < 1e-12).sum()), farkas=cert)
n = mode
src_, plan = dict(A_totals_under_C=('C', 'A'), C_totals_under_A=('A', 'C'), A_totals_under_Ahalf_b=('Ab', 'A'), C_totals_under_Chalf_b=('Cb', 'C'))[n]
Fk = tables(dict(A=M['A'], C=M['C'], Ab=half['A'][1], Cb=half['C'][1])[src_])
o = best_mult(Fk, tot[plan]); print(n, o); json.dump(o, open(f'results/probes/p3_ctl_{n}.json', 'w'), indent=1)
