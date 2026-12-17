"""E-0138 p3 (offline, CPU): is C's plan change a layer-scale effect or within-layer reversals?
usage: python3 code/p3.py [data_dir]   (data_dir = dpwork/E-0138/results with stage1/*.npz, plans/bits_*.npy)"""
import sys, json, numpy as np
from collections import Counter
from scipy.optimize import linprog
D = sys.argv[1] if len(sys.argv) > 1 else '/SSD/actquant_rloop/E-0138/dpwork/E-0138/results'
menu = [2, 3, 4, 6, 8]; MB = 128
hb = lambda b: b * MB * MB // 8 + 2 * MB + (2 * MB * MB // 32 if b == 2 else 2 * MB)
units = [hb(w) // 128 for w in menu]; REF = 6998368; FIX = 8 * (MB + MB + 8) * 768 + 96; BU = (REF - FIX) // 128
L, H = 24, 32; TOL = 1e-12
def load(f, k='cost'): return 4.6e-4 * np.load(f'{D}/stage1/{f}.npz')[k][:, :5].astype(float)
M = {'A': load('arm_A'), 'C': load('arm_C')}
half = {'A': [load('A_wt2', 'cost_a'), load('A_wt2', 'cost_b')], 'C': [load('C_ce24', 'cost_a'), load('C_ce24', 'cost_b')]}
P = {k: np.array([menu.index(w) for w in np.load(f'{D}/plans/bits_{k}.npy')]).reshape(L, H) for k in 'AC'}
close = lambda a, b: abs(a - b) <= TOL * max(abs(a), abs(b))
def layer_dp(c1, c2):
    """exact-total DP over 32 heads: lexicographic (c1, c2) minimum, number of c1-optima, backpointers"""
    T = max(units) * H + 1
    f = np.full(T, np.inf); g = np.full(T, np.inf); cnt = np.zeros(T); f[0] = g[0] = 0; cnt[0] = 1
    back = np.zeros((H, T), np.int8) - 1
    for i in range(H):
        nf = np.full(T, np.inf); ng = nf.copy(); nc = np.zeros(T)
        for j, u in enumerate(units):
            a = f[:T - u] + c1[i, j]; b = g[:T - u] + c2[i, j]; A = nf[u:]; B = ng[u:]; C = nc[u:]
            fin = np.isfinite(a)
            with np.errstate(invalid='ignore'):
                eq = fin & np.isfinite(A) & (np.abs(a - A) <= TOL * np.abs(A))
            lt = fin & (a < A) & ~eq
            C[lt] = cnt[:T - u][lt]; C[eq] += cnt[:T - u][eq]
            take = lt | (eq & (b < B))
            A[take] = a[take]; B[take] = b[take]; back[i, u:][take] = j
        f, g, cnt = nf, ng, nc
    return f, g, cnt, back
def trace(back, t):
    b = np.empty(H, int)
    for i in range(H - 1, -1, -1): b[i] = back[i, t]; t -= units[b[i]]
    assert t == 0; return b
cost = lambda m, l, b: float(m[l * H + np.arange(H), b].sum())
tot = {k: np.array([sum(units[j] for j in P[k][l]) for l in range(L)]) for k in 'AC'}
res = dict(budget_units=BU, plan_units={k: int(tot[k].sum()) for k in 'AC'}, layers=[])
F = {k: [] for k in 'AC'}; tables = {k: [] for k in 'AC'}
trans = {k: Counter() for k in 'AC'}; swaps = {k: Counter() for k in 'AC'}
for l in range(L):
    sl = slice(l * H, (l + 1) * H); ca, cc = M['A'][sl], M['C'][sl]
    A = layer_dp(ca, cc); C = layer_dp(cc, ca)
    for k, X in (('A', A), ('C', C)):
        F[k].append(X[0]); ok = np.where(np.isfinite(X[0]))[0]
        tables[k].append(dict(units=ok.tolist(), min_cost=X[0][ok].tolist(), n_optima=X[2][ok].tolist()))
    r = dict(layer=l, units={k: int(tot[k][l]) for k in 'AC'}, at={})
    feas = np.where(np.isfinite(A[0]))[0]
    r['n_totals'] = len(feas)
    r['n_totals_no_common'] = int(sum(not close(A[1][t], C[0][t]) for t in feas))
    r['n_totals_tied'] = int(sum(A[2][t] > 1 or C[2][t] > 1 for t in feas))
    r['nonmonotone_steps'] = {k: int((np.diff(M[k][sl], axis=1) > 0).sum()) for k in 'AC'}
    for k in 'AC':
        t = tot[k][l]; bA = trace(A[3], t); bC = trace(C[3], t)
        common = close(A[1][t], C[0][t])
        gapC = cost(M['C'], l, bA) - C[0][t]; gapA = cost(M['A'], l, bC) - A[0][t]
        d = Counter(f'{menu[x]}>{menu[y]}' for x, y in zip(bA, bC) if x != y)
        if not common: trans[k] += d
        # strict two-head swaps: from the A-conditional optimum, same bytes, strictly cheaper under C
        sw = []
        for i in range(H):
            for j in range(i + 1, H):
                x, y = bA[i], bA[j]
                if x == y: continue
                if y > x: hi, lo, x2, y2 = j, i, y, x
                else: hi, lo, x2, y2 = i, j, x, y
                h, q = l * H + hi, l * H + lo
                dC = M['C'][h, y2] + M['C'][q, x2] - M['C'][h, x2] - M['C'][q, y2]
                dA = M['A'][h, y2] + M['A'][q, x2] - M['A'][h, x2] - M['A'][q, y2]
                if dC < -TOL * abs(M['C'][h, x2]) and dA > 0:
                    robust = all(z[h, y2] + z[q, x2] < z[h, x2] + z[q, y2] for z in half['C']) and \
                             all(z[h, y2] + z[q, x2] > z[h, x2] + z[q, y2] for z in half['A'])
                    sw.append(dict(head_hi=hi, head_lo=lo, widths=[menu[x2], menu[y2]], dA=float(dA), dC=float(dC), rel_dC=float(-dC / C[0][t]), split_half_robust=bool(robust)))
        for s in sw: swaps[k][f'{s["widths"][0]}<>{s["widths"][1]}'] += 1
        rob = (not common) and all(cost(z, l, bA) > cost(z, l, bC) for z in half['C']) and all(cost(z, l, bC) > cost(z, l, bA) for z in half['A'])
        sw.sort(key=lambda s: -s['rel_dC'])
        r['at'][k] = dict(t=int(t), common=bool(common), n_heads_differ=int((bA != bC).sum()), rel_gap_A_opt_under_C=float(gapC / C[0][t]),
                          rel_gap_C_opt_under_A=float(gapA / A[0][t]), split_half_robust=bool(rob), transitions_A_to_C=dict(d),
                          n_swaps=len(sw), n_swaps_robust=sum(s['split_half_robust'] for s in sw), top_swaps=sw[:3],
                          bits_A_opt=[menu[x] for x in bA], bits_C_opt=[menu[x] for x in bC])
    # saved plans at their own totals
    r['saved'] = {}
    for k, o in (('A', 'C'), ('C', 'A')):
        t = tot[k][l]; own = F[k][l][t]; oth = F[o][l][t]
        r['saved'][k] = dict(rel_gap_own=float(cost(M[k], l, P[k][l]) / own - 1), rel_gap_other=float(cost(M[o], l, P[k][l]) / oth - 1),
                             heads_differ_from_other_opt=int((P[k][l] != trace((C if o == 'C' else A)[3], t)).sum()),
                             mean_width=float(np.mean([menu[x] for x in P[k][l]])))
    res['layers'].append(r)
res['transitions_in_reversing_layers'] = {k: dict(v) for k, v in trans.items()}
res['swap_width_pairs'] = {k: dict(v) for k, v in swaps.items()}
json.dump(dict(menu=menu, units=units, tables=tables), open('results/probes/p3_layer_tables.json', 'w'))
# ---- layer-total DP (units are even) and multiplier LP
def total_dp(Fk, m):
    B = BU // 2; v = np.full(B + 1, np.inf); v[0] = 0; back = []
    for l in range(L):
        ts = np.where(np.isfinite(Fk[l]))[0]; nv = np.full(B + 1, np.inf); bk = np.zeros(B + 1, np.int32) - 1
        for t in ts:
            u = t // 2
            if u > B: continue
            c = v[:B + 1 - u] + m[l] * Fk[l][t]; w = c < nv[u:]; nv[u:][w] = c[w]; bk[u:][w] = t
        v = nv; back.append(bk)
    r = int(np.argmin(v)); best = v[r]; ts = np.empty(L, int)
    for l in range(L - 1, -1, -1): ts[l] = back[l][r]; r -= ts[l] // 2
    return ts, float(best)
def solve(Fk, t0, cuts, obj=None):
    """obj None: maximize min m (sum m = 24). obj=(l, ref, sign): min sign*m_l with m_ref = 1."""
    base = np.array([Fk[l][t0[l]] for l in range(L)])
    for it in range(3000):
        A_ub = [-d / np.abs(d).max() for d in cuts]
        if obj is None:
            c = np.r_[np.zeros(L), -1]; A_ub = [np.r_[a, 0] for a in A_ub] + [np.r_[-np.eye(L)[l], 1] for l in range(L)]
            r = linprog(c, A_ub=A_ub, b_ub=np.zeros(len(A_ub)), A_eq=[np.r_[np.ones(L), 0]], b_eq=[L], bounds=[(0, None)] * (L + 1), method='highs')
        else:
            l, ref, s = obj; c = np.zeros(L); c[l] = s
            r = linprog(c, A_ub=A_ub or None, b_ub=np.zeros(len(A_ub)) if A_ub else None, A_eq=[np.eye(L)[ref]], b_eq=[1], bounds=[(0, 1e9)] * L, method='highs')
        if r.status != 0: return None, r.status, it
        m = r.x[:L]
        if obj is None and r.x[L] <= 1e-9: return None, 'min_m_is_zero', it
        ts, best = total_dp(Fk, m); val = float(m @ base)
        if best >= val * (1 - 1e-10): return m, 'ok', it
        d = np.array([Fk[l][ts[l]] - Fk[l][t0[l]] for l in range(L)])
        if any(np.array_equal(d, x) for x in cuts): return m, 'ok_within_solver_tol', it
        cuts.append(d)
    return None, 'iteration_limit', it
def single_exchange(Fk, t0, m):
    """number of strictly improving two-layer byte moves"""
    n = 0
    for a in range(L):
        for b in range(a + 1, L):
            x = np.where(np.isfinite(Fk[a]))[0]; y = t0[a] + t0[b] - x; k = (y >= 0) & (y < len(Fk[b])); x, y = x[k], y[k]
            n += bool(np.nanmin(m[a] * Fk[a][x] + m[b] * Fk[b][y]) < (m[a] * Fk[a][t0[a]] + m[b] * Fk[b][t0[b]]) * (1 - 1e-12))
    return n
lp = {}
for name, src, plan in (('A_totals_under_C', 'C', 'A'), ('A_totals_under_A', 'A', 'A'), ('C_totals_under_A', 'A', 'C'), ('C_totals_under_C', 'C', 'C')):
    t0 = tot[plan]; ts, best = total_dp(F[src], np.ones(L)); val = sum(F[src][l][t0[l]] for l in range(L))
    o = dict(rel_gap_at_m1=float(val / best - 1), layers_differ_at_m1=int((ts != t0).sum()), improving_layer_pairs_at_m1=single_exchange(F[src], t0, np.ones(L)))
    if src != plan:
        cuts = []; m, st, it = solve(F[src], t0, cuts); o.update(status=str(st), iterations=it, n_cuts=len(cuts), m=None if m is None else m.tolist())
        if m is not None:
            ref = 12; o['m_ref_layer'] = ref; o['range'] = []
            o['dp_layers_differ_at_m'] = int((total_dp(F[src], m)[0] != t0).sum())
            for l in range(L):
                rng = []
                for s in (1, -1):
                    x, st, _ = solve(F[src], t0, cuts, (l, ref, s)); rng.append(None if x is None else float(x[l]))
                o['range'].append(rng)
    lp[name] = o
    print(name, {k: v for k, v in o.items() if k not in ('m', 'range')}, flush=True)
res['lp'] = lp
res['A_allocation_exactly_optimal_under_positive_multipliers_under_C'] = bool(all(r['at']['A']['common'] for r in res['layers']) and lp['A_totals_under_C']['status'].startswith('ok'))
json.dump(res, open('results/probes/p3.json', 'w'), indent=1)
for r in res['layers']:
    a, c, s = r['at']['A'], r['at']['C'], r['saved']
    print(r['layer'], r['units']['A'], r['units']['C'], *[(x['common'], x['split_half_robust'], x['n_heads_differ'], x['n_swaps'], x['n_swaps_robust'], f"{x['rel_gap_A_opt_under_C']:.3g}", f"{x['rel_gap_C_opt_under_A']:.3g}") for x in (a, c)],
          [f"{s[k][q]:.3g}" for k in 'AC' for q in ('rel_gap_own', 'rel_gap_other')], r['n_totals_no_common'], r['n_totals'], r['n_totals_tied'], r['nonmonotone_steps'])
print(res['plan_units'], BU, res['transitions_in_reversing_layers'], res['swap_width_pairs'], res['A_allocation_exactly_optimal_under_positive_multipliers_under_C'])
