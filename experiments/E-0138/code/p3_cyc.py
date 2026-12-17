"""p3 exact multiplier check without LP (CPU). Necessary conditions for m>0 making layer totals t0 optimal: every two-layer byte
move is non-improving, i.e. log m_b - log m_a >= w[a,b] = max over moves (a gains bytes, b loses) of log(gain_a / loss_b).
These are difference constraints: infeasible iff the graph has a positive cycle (max mean cycle > 0)."""
import json, numpy as np
src = open('code/p3.py').read(); exec(src.split("tot = {k:")[0])
tot = {k: np.array([sum(units[j] for j in P[k][l]) for l in range(L)]) for k in 'AC'}
def tables(X): return [layer_dp(X[l*H:(l+1)*H], X[l*H:(l+1)*H])[0] for l in range(L)]
def check(F, t0):
    w = np.full((L, L), -np.inf); arg = {}; free = []
    for a in range(L):
        for b in range(L):
            if a == b: continue
            d = np.arange(-4000, 4001); d = d[d != 0]; x = t0[a] + d; y = t0[b] - d
            k = (x >= 0) & (x < len(F[a])) & (y >= 0) & (y < len(F[b])); d, x, y = d[k], x[k], y[k]
            k = np.isfinite(F[a][x]) & np.isfinite(F[b][y]); d, x, y = d[k], x[k], y[k]
            ga = F[a][t0[a]] - F[a][x]; lb = F[b][y] - F[b][t0[b]]
            if ((ga > 0) & (lb <= 0)).any(): free.append((a, b))
            s = (ga > 0) & (lb > 0)
            if s.any():
                r = np.log(ga[s] / lb[s]); i = int(np.argmax(r)); w[a, b] = r[i]; arg[a, b] = int(d[s][i])
    # Karp max mean cycle
    D_ = np.full((L + 1, L), -np.inf); D_[0] = 0
    for k in range(1, L + 1): D_[k] = (D_[k-1][:, None] + w).max(0)
    lam = max(min((D_[L, v] - D_[k, v]) / (L - k) for k in range(L) if np.isfinite(D_[k, v])) for v in range(L) if np.isfinite(D_[L, v]))
    two = [(a, b, float(w[a, b] + w[b, a])) for a in range(L) for b in range(a+1, L) if w[a, b] + w[b, a] > 1e-9]
    worst = max(two, key=lambda z: z[2]) if two else None
    return dict(feasible_two_layer=bool(lam <= 1e-9 and not free), max_mean_cycle_log=float(lam), discount_factor=float(np.exp(lam)),
                infeasible_pairs=len(two), pairs=L*(L-1)//2, moves_improving_for_any_m=len(free),
                worst_pair=None if not worst else dict(a=worst[0], b=worst[1], log_excess=worst[2], move_a_units=arg[worst[0], worst[1]], move_b_units=arg[worst[1], worst[0]]))
F = dict(A=tables(M['A']), C=tables(M['C']), Aa=tables(half['A'][0]), Ab=tables(half['A'][1]), Ca=tables(half['C'][0]), Cb=tables(half['C'][1]))
out = {}
for n, f, p in (('A_totals_under_C', 'C', 'A'), ('C_totals_under_A', 'A', 'C'), ('A_totals_under_A', 'A', 'A'), ('C_totals_under_C', 'C', 'C'),
                ('A_totals_under_Ahalf_a', 'Aa', 'A'), ('A_totals_under_Ahalf_b', 'Ab', 'A'), ('C_totals_under_Chalf_a', 'Ca', 'C'), ('C_totals_under_Chalf_b', 'Cb', 'C')):
    out[n] = check(F[f], tot[p]); print(n, out[n], flush=True)
json.dump(out, open('results/probes/p3_cyc.json', 'w'), indent=1)
