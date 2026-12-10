"""Items 2-3 (CPU): R_l from raw/item2, re-allocations at GGA@44's exact bytes -> results/plans.pt, realloc.json.
Score of non-pivot head h (layer l) at width b: c_h(b) * (1 + lam * s * R_l / C_l), C_l = sum_h c_h(b_GGA) over the
layer's non-pivot heads, s = sum_l C_l / sum_l R_l: at GGA's widths the KV term of layer l totals lam * s * R_l (lam = 1
equates totals) and follows the head's own GGA cost with width. R_l < 0 is set to 0; R_l uses the 32 alloc documents
only. Pivots stay GGA's. Exact DP over bytes (unit 256), total fixed to GGA@44's.
layer0: every non-pivot layer-0 head at 8 b, the rest by GGA's cost, same bytes."""
import json, os, sys
import numpy as np, torch
raw = sys.argv[1] if len(sys.argv) > 1 else "results/raw/item2"
out = sys.argv[2] if len(sys.argv) > 2 else "results"
U = {2: 21, 4: 34, 6: 50, 8: 66, 16: 128}; W = [2, 4, 6, 8]


def exact_dp(cost, total, allowed=None):
    n = len(cost); dp = np.full(total + 1, np.inf); dp[0] = 0; back = np.full((n, total + 1), -1, np.int8)
    for i in range(n):
        nx = np.full(total + 1, np.inf)
        for j, b in enumerate(W):
            if allowed is not None and not allowed[i, j]: continue
            u = U[b]; t = dp[:total + 1 - u] + cost[i, j]; m = t < nx[u:]
            nx[u:][m] = t[m]; back[i, u:][m] = j
        dp = nx
    assert np.isfinite(dp[total]), "exact byte total unreachable"
    r, o = total, np.empty(n, int)
    for i in range(n - 1, -1, -1):
        j = back[i, r]; o[i] = W[j]; r -= U[W[j]]
    return o, dp[total]


def main():
    C = torch.load("results/gga_costs.pt"); cost = C["cost"].numpy().astype(float); gga = C["plan_frozen"].numpy()
    L = np.repeat(np.arange(24), 32); np_ = gga != 16
    z = lambda split, n: np.load(f"{raw}/{split}.{n}.npz")["nll"][:, 1280:2048].mean(1)
    R = np.array([(z("alloc", f"pert{l}") - z("alloc", f"kvswap{l}")).mean() for l in range(24)])
    Rp = R.clip(0); at = cost[np.arange(768), [W.index(b) if b != 16 else 0 for b in gga]] * np_
    Cl = np.bincount(L, at, 24); s = Cl.sum() / Rp.sum()
    tot = sum(U[b] for b in gga[np_]); plans = {"gga": gga}; info = {}
    for nm, lam in (("lam0", 0), ("lam1", 1), ("lam10", 10)):
        o, v = exact_dp(cost[np_] * (1 + lam * s * Rp / Cl)[L[np_]][:, None], tot)
        p = gga.copy(); p[np_] = o; plans[nm] = p
    al = np.ones((np_.sum(), 4), bool); al[L[np_] == 0] = [False, False, False, True]
    p = gga.copy(); p[np_], _ = exact_dp(cost[np_], tot, al); plans["layer0"] = p
    for nm, p in plans.items():
        by = 256 * sum(U[b] for b in p); assert by == 7465984, (nm, by)
        ch = p != gga; c0 = p != plans["lam0"]
        info[nm] = dict(bytes=by, hist={b: int((p == b).sum()) for b in U}, int_sum=int(p[p != 16].sum()),
            changed_vs_gga=int(ch.sum()), changed_vs_lam0=int(c0.sum()),
            mean_by_layer=[round(float(p[L == l].mean()), 3) for l in range(24)],
            gga_cost=float((cost[np_, [W.index(b) for b in p[np_]]]).sum()),
            heads=[dict(gdn=int(L[i]), head=int(i % 32), gga=int(gga[i]), new=int(p[i])) for i in np.flatnonzero(ch)])
    json.dump(dict(R=R.tolist(), C_layer=Cl.tolist(), s=float(s), weight_lam1=(1 + s * Rp / Cl).tolist(), plans=info), open(out + "/realloc.json", "w"), indent=1)
    torch.save({n: {l: torch.tensor(plans[n][L == l]) for l in range(24)} for n in ("gga", "lam1", "lam10", "layer0")}, out + "/plans.pt")
    for n, i in info.items(): print(n, {k: v for k, v in i.items() if k != "heads"})


if __name__ == "__main__":
    main()
