"""E-0075 item 2: scores from split A, allocations at GGA@44's budget under each score, disputes, the replay plan.

Scores per (layer, head, option), averaged over split-A traces (per-trace sums over the W-token window):
  full   = 1/2 E[(sum_n <G_n, e_n>)^2]                (= 1/2 E[D^2]; all cross terms)
  within = 1/2 E[sum_n <G_n, e_n>^2]                  (cross-time terms dropped)
  diag   = 1/2 E[sum_n sum_ij (G_n * e_n)_ij^2]       (GGA's Eq. 8 form, same injected errors; cross-entry also dropped)
  tau    = E[sum_n ||e_n||^2 / N] * min(tau_h, W)     (loss-free time-constant rule: the stationary error energy of an
                                                       error that persists tau_h tokens; tau_h = E-0067's probe)
  diagfp = GGA's own Eq. 8 on the exact states every 8th token (options 0..7 only; reported, not allocated)
Allocation = GGA's two-stage rule on the 16-option menu (units of 1/32 b: 32 b, +33 with PW): a preliminary DP over all
768 heads at 4 b x 768, the 32 heads with the largest residual cost become fp16 pivots, the rest re-allocated at
(4 x 768 - 8 x 32) b = GGA@44's B_int. Writes results/alloc.json, results/replay_plan.json."""
import argparse, glob, json, os
import numpy as np
import common as C

p = argparse.ArgumentParser()
p.add_argument("--score_dir", required=True)
p.add_argument("--out", required=True)
p.add_argument("--kmax", type=int, default=40)
p.add_argument("--W", type=int, default=1024)
a = p.parse_args()
A, B = C.split()
files = [f for f in sorted(glob.glob(f"{a.score_dir}/*.npz")) if int(os.path.basename(f)[:-4]) in A]
Z = [np.load(f) for f in files]
n = len(Z)
L, O1, H = Z[0]["D"].shape
mean = lambda f: np.mean([f(z) for z in Z], 0)
S = {"full": 0.5 * mean(lambda z: z["D"] ** 2), "within": 0.5 * mean(lambda z: z["within"]),
     "diag": 0.5 * mean(lambda z: z["diag"])}
tau = np.load(C.TAU)["tau"]                                            # [L, H] tokens
S["tau"] = mean(lambda z: z["energy"] / z["N"]) * np.minimum(tau, a.W)[:, None, :]
dfp = np.full((L, O1, H), np.nan)
dfp[:, :8] = 0.5 * mean(lambda z: z["diagfp"] / max(int(z["N"]) // 8, 1))
S["diagfp"] = dfp
units = np.array(C.UNITS)


def dp(cost, units_, budget):
    """Exact multiple-choice knapsack over option indices; returns the chosen option per unit."""
    nh, no = cost.shape
    budget = int(min(budget, nh * units_.max()))
    best = np.full(budget + 1, np.inf); best[0] = 0.
    back = np.full((nh, budget + 1), -1, dtype=np.int8)
    for i in range(nh):
        nxt = np.full_like(best, np.inf)
        for j in range(no):
            u = units_[j]
            trial = best[:budget + 1 - u] + cost[i, j]
            better = trial < nxt[u:]
            nxt[u:][better] = trial[better]
            back[i, u:][better] = j
        best = nxt
    rem = int(best.argmin())
    out = np.empty(nh, dtype=int)
    for i in range(nh - 1, -1, -1):
        out[i] = back[i, rem]
        rem -= units_[out[i]]
    assert rem >= 0
    return out


def allocate(score, menu=16):
    c = score[:, :menu].transpose(0, 2, 1).reshape(L * H, menu)       # [L*H, options]
    c = c / np.median(c[c > 0])
    first = dp(c, units[:menu], 4 * 32 * L * H)
    risk = c[np.arange(L * H), first]
    piv = np.zeros(L * H, bool); piv[np.argsort(-risk, kind="stable")[:32]] = True
    out = np.full(L * H, C.PIVOT)
    out[~piv] = dp(c[~piv], units[:menu], 32 * (4 * L * H - 8 * 32))
    return out.reshape(L, H)


alloc = {k: allocate(S[k]) for k in ("full", "diag", "within", "tau")}
alloc["diagfp_rtnweyl"] = allocate(np.nan_to_num(S["diagfp"], nan=np.inf), menu=8)
locked = C.plan_options(C.load_plan())
alloc["gga44_locked"] = locked


def bpv(al):
    return float(np.mean([C.UNITS[o] for o in al.flatten()]) / 32)


def hist(al):
    return {C.OPT_NAMES[o]: int((al == o).sum()) for o in np.unique(al)}


def disp(x, y):
    d = x != y
    return {"n": int(d.sum()), "share": float(d.mean())}


summ = {"n_A": n, "A_ids": [int(os.path.basename(f)[:-4]) for f in files], "W": a.W,
        "alloc": {k: {"nominal_bpv": bpv(v), "hist": hist(v)} for k, v in alloc.items()},
        "disputes": {f"{x}_vs_{y}": disp(alloc[x], alloc[y]) for x, y in
                     [("full", "diag"), ("full", "tau"), ("diag", "tau"), ("full", "within"), ("within", "diag"),
                      ("full", "gga44_locked"), ("diag", "gga44_locked"), ("tau", "gga44_locked"),
                      ("diagfp_rtnweyl", "gga44_locked")]},
        "three_way_all_differ": int(((alloc["full"] != alloc["diag"]) & (alloc["full"] != alloc["tau"])
                                     & (alloc["diag"] != alloc["tau"])).sum())}
# score agreement over heads: Spearman of per-option scores, full vs diag
from scipy.stats import spearmanr
summ["spearman_full_diag_per_option"] = {C.OPT_NAMES[o]: float(spearmanr(S["full"][:, o].ravel(),
                                                                          S["diag"][:, o].ravel())[0]) for o in range(16)}
summ["spearman_diag_diagfp_per_option"] = {C.OPT_NAMES[o]: float(spearmanr(S["diag"][:, o].ravel(),
                                                                            S["diagfp"][:, o].ravel())[0]) for o in range(8)}
summ["ratio_full_over_diag_median_per_option"] = {C.OPT_NAMES[o]: float(np.median(S["full"][:, o] / S["diag"][:, o]))
                                                  for o in range(17)}
summ["ratio_within_over_diag_median_per_option"] = {C.OPT_NAMES[o]: float(np.median(S["within"][:, o] / S["diag"][:, o]))
                                                    for o in range(17)}
# error statistics (bias, autocorrelation) per option, median over heads
E = mean(lambda z: z["energy"]); Es = mean(lambda z: z["esum"]); Ea = mean(lambda z: z["eabs"])
AC = mean(lambda z: z["ac"]); XL = mean(lambda z: z["xl"]); WI = mean(lambda z: z["within"])
NN = float(np.mean([z["N"] for z in Z]))
summ["error_stats"] = {C.OPT_NAMES[o]: {
    "bias_rel_median": float(np.median(np.abs(Es[:, o]) / np.maximum(Ea[:, o], 1e-30))),
    "acf_e_median": {str(lg): float(np.median(AC[:, j, o] / np.maximum(E[:, o], 1e-30))) for j, lg in enumerate((1, 2, 4, 8, 16, 32, 64))},
    "xcorr_median": {str(lg): float(np.median(XL[:, j, o] / np.maximum(WI[:, o], 1e-30))) for j, lg in enumerate((1, 2, 4, 8, 16, 32, 64))},
} for o in range(17)}

# exchanges: heads where full and diag allocations differ; x = diag's option, y = full's option
rng = np.random.RandomState(75001)
cand = [(l, h) for l in range(L) for h in range(H) if alloc["full"][l, h] != alloc["diag"][l, h]]
summ["n_dispute_heads_full_diag"] = len(cand)
pick = sorted(rng.choice(len(cand), size=min(a.kmax, len(cand)), replace=False).tolist()) if cand else []
ex, cfgs = [], {("base",): 0}
for i in pick:
    l, h = cand[i]
    x, y = int(alloc["diag"][l, h]), int(alloc["full"][l, h])
    ids = []
    for o in (x, y):
        key = ("base",) if o == locked[l, h] else (l, h, o)
        cfgs.setdefault(key, len(cfgs)); ids.append(cfgs[key])
    pred = {k: float(S[k][l, y, h] - S[k][l, x, h]) for k in ("full", "within", "diag", "tau", "diagfp")}
    ex.append({"l": l, "h": h, "x": x, "y": y, "x_name": C.OPT_NAMES[x], "y_name": C.OPT_NAMES[y],
               "locked": C.OPT_NAMES[locked[l, h]], "cfg_x": ids[0], "cfg_y": ids[1],
               "units_x": C.UNITS[x], "units_y": C.UNITS[y], "pred": pred, "tau": float(tau[l, h])})
summ["n_exchanges_replayed"] = len(ex)
cfg_list = [{"cid": v, "l": None if k == ("base",) else k[0], "h": None if k == ("base",) else k[1],
             "opt": None if k == ("base",) else k[2]} for k, v in sorted(cfgs.items(), key=lambda kv: kv[1])]
cfg_list.append({"cid": -1, "fp": True})
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump({"configs": cfg_list, "exchanges": ex, "B_ids": B}, open(f"{a.out}/replay_plan.json", "w"), indent=1)
np.savez_compressed(f"{a.out}/scores.npz", **{k: v for k, v in S.items()}, **{"alloc_" + k: v for k, v in alloc.items()})
json.dump(summ, open(f"{a.out}/alloc.json", "w"), indent=1)
print(json.dumps({k: summ[k] for k in ("disputes", "n_dispute_heads_full_diag", "n_exchanges_replayed")}, indent=1))
print(json.dumps(summ["alloc"], indent=1))
