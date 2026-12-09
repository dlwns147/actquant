"""E-0075 items 3-4 and the decision conditions. Reads <res>/alloc.json, replay_plan.json, replay/*.npz (+ E-0067 walls).
Per exchange (head l,h; x = diag's option, y = full's option, both on top of GGA@44's locked allocation), per split-B
item: dL_whole = sum_t valid (CE_y - CE_x) over the W forced tokens; dL_stop = sum_t w_t (CE_y - CE_x) / sum_t w_t with
w_t = fp's p(</think>) + p(<|im_end|>) at t (the stop-position weighting). Measured sign = sign of the item mean.
Each score's predicted sign = sign(score(h, y) - score(h, x)) (split A). Sign accuracy over exchanges; bootstrap over
split-B items (2,000 resamples, seed 75002) for accuracy differences. Within-write vs cross-time share of the predicted
full - diag difference: d_xentry = d(within) - d(diag), d_cross = d(full) - d(within).
Writes <res>/per_unit.jsonl, metrics.json, outputs.jsonl, table.md."""
import argparse, glob, json
import numpy as np
import common as C

p = argparse.ArgumentParser()
p.add_argument("--res", required=True)
p.add_argument("--replay_dir", default=None)
p.add_argument("--nboot", type=int, default=2000)
a = p.parse_args()
R = a.res
summ = json.load(open(f"{R}/alloc.json"))
rp = json.load(open(f"{R}/replay_plan.json"))
ex = rp["exchanges"]
item, cid, ce, ps, valid, walls = [], [], [], [], [], {}
for f in sorted(glob.glob(f"{a.replay_dir or R + '/replay'}/replay_*.npz")):
    z = np.load(f)
    item.append(z["item"]); cid.append(z["cid"]); ce.append(z["ce"]); ps.append(z["ps"]); valid.append(z["valid"])
    walls[f.split("/")[-1]] = float(z["wall_s"])
item, cid, ce, ps, valid = map(np.concatenate, (item, cid, ce, ps, valid))
items = sorted(set(item.tolist()))
row = {(int(i), int(c)): k for k, (i, c) in enumerate(zip(item, cid))}
wstop = {i: ps[row[(i, -1)]] * valid[row[(i, -1)]] for i in items if (i, -1) in row}
SC = ("full", "diag", "tau", "within", "diagfp")
per_unit, outputs, dW, dS = [], [], [], []
for e_i, e in enumerate(ex):
    dw, ds = [], []
    for i in items:
        rx, ry = row[(i, e["cfg_x"])], row[(i, e["cfg_y"])]
        d = (ce[ry] - ce[rx]) * valid[rx]
        dw.append(d.sum())
        w = wstop.get(i)
        ds.append((d * w).sum() / max(w.sum(), 1e-30) if w is not None else np.nan)
    dW.append(dw); dS.append(ds)
dW, dS = np.array(dW), np.array(dS)                                   # [E, n_items]
pred = {k: np.array([e["pred"][k] for e in ex]) for k in SC}
eq = np.array([e["units_x"] == e["units_y"] for e in ex])
raw_dis = np.sign(pred["full"]) != np.sign(pred["diag"])


def acc(meas, k, mask=None):
    m = np.ones(len(ex), bool) if mask is None else mask
    s = np.sign(meas)
    ok = (np.sign(pred[k]) == s) & (s != 0) & m
    return float(ok.sum() / max(((s != 0) & m).sum(), 1)), int(((s != 0) & m).sum())


rng = np.random.RandomState(75002)
out = {"n_exchanges": len(ex), "n_items_B": len(items), "n_equal_bytes": int(eq.sum()),
       "n_raw_sign_disagree_full_diag": int(raw_dis.sum()), "accuracy": {}, "boot": {}}
for nm, D in (("whole", dW), ("stop", dS)):
    meas = np.nanmean(D, 1)
    for subset, m in (("all", None), ("raw_sign_disagree", raw_dis), ("equal_bytes", eq), ("unequal_bytes", ~eq)):
        out["accuracy"][f"{nm}/{subset}"] = {k: acc(meas, k, m) for k in SC}
    bs = {f"{x}-{y}": [] for x, y in (("full", "diag"), ("full", "tau"))}
    for _ in range(a.nboot):
        j = rng.randint(0, D.shape[1], D.shape[1])
        mb = np.nanmean(D[:, j], 1)
        for x, y in (("full", "diag"), ("full", "tau")):
            bs[f"{x}-{y}"].append(acc(mb, x)[0] - acc(mb, y)[0])
    out["boot"][nm] = {k: {"point": acc(meas, k.split("-")[0])[0] - acc(meas, k.split("-")[1])[0],
                           "lo95": float(np.percentile(v, 2.5)), "hi95": float(np.percentile(v, 97.5))}
                       for k, v in bs.items()}
    # how many exchanges have a measured sign that is stable under the bootstrap (>= 95% same sign)
    se = D.std(1, ddof=1) / np.sqrt(D.shape[1])
    out[f"n_sign_resolved_2se_{nm}"] = int((np.abs(meas) > 2 * se).sum())
dx = pred["within"] - pred["diag"]; dc = pred["full"] - pred["within"]
out["share_cross_time_of_full_minus_diag"] = float(np.abs(dc).sum() / max(np.abs(dc).sum() + np.abs(dx).sum(), 1e-30))
out["share_cross_time_median"] = float(np.median(np.abs(dc) / np.maximum(np.abs(dc) + np.abs(dx), 1e-30))) if len(ex) else None
# item 4: cost (E-0067 bs-100 s/step at 8K; this run's replay walls)
s_gga, s_pw, s_fp = 0.359, 0.684, 0.107
picks = summ["alloc"]
pw_share = {k: sum(v for n_, v in picks[k]["hist"].items() if n_.endswith("+pw")) / 768 for k in ("full", "diag", "tau")}
proj = {}
for k in ("full", "diag", "tau"):
    s = s_gga + pw_share[k] * (s_pw - s_gga)
    proj[k] = 3 * 16384 * s / 3600                                    # 300 items = 3 batches of 100, 16K steps
proj["diag"] = 3 * 16384 * s_gga / 3600                               # diag pick = GGA@44 (locked, no PW)
out["verdict_projection"] = {"pw_share": pw_share, "gpu_h_per_pick_16K": proj, "total_gpu_h_16K": sum(proj.values()),
                             "basis": "E-0067 bs-100 s/step at 8K (GGA 0.359, GGA+PW 0.684), linear in PW share, "
                                      "16,384 steps x 3 batches; attention growth beyond 8K not included (lower bound)"}
out["replay_walls_s"] = walls
d = summ["disputes"]
out["conditions"] = {
    "a": {"share_full_vs_diag": d["full_vs_diag"]["share"], "full_vs_locked": d["full_vs_gga44_locked"],
          "met": d["full_vs_diag"]["share"] >= 0.05 and d["full_vs_diag"]["n"] > 0},
    "b": {"whole": out["boot"]["whole"], "stop": out["boot"]["stop"],
          "met_whole": out["boot"]["whole"]["full-diag"]["point"] >= 0.15 and out["boot"]["whole"]["full-diag"]["lo95"] > 0
                       and out["boot"]["whole"]["full-tau"]["point"] > 0},
    "c": {"share_cross_time": out["share_cross_time_of_full_minus_diag"],
          "met": out["share_cross_time_of_full_minus_diag"] > 0.05},
    "d": {"total_gpu_h_16K": sum(proj.values()), "met": sum(proj.values()) <= 40}}
for e_i, e in enumerate(ex):
    for k in ("full", "diag", "tau"):
        per_unit.append({"metric": "sign_correct_whole", "group": k, "unit": f"L{e['l']}H{e['h']}", "split": "B",
                         "value": int(np.sign(pred[k][e_i]) == np.sign(np.nanmean(dW[e_i]))),
                         "by": {"bytes": "equal" if eq[e_i] else "unequal", "pair": f"{e['x_name']}->{e['y_name']}"}})
    outputs.append({**e, "dL_whole_mean": float(dW[e_i].mean()), "dL_whole_se": float(dW[e_i].std(ddof=1) / np.sqrt(len(items))) if len(items) > 1 else None,
                    "dL_stop_mean": float(np.nanmean(dS[e_i])), "dL_whole_per_item": dW[e_i].round(5).tolist()})
with open(f"{R}/per_unit.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in per_unit)
with open(f"{R}/outputs.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in outputs)
json.dump({"items": out, "alloc": summ}, open(f"{R}/metrics.json", "w"), indent=1)
lines = ["| exchange | x (diag) -> y (full) | locked | tau | pred full | pred diag | pred tau | dL whole (SE) | dL stop |",
         "|---|---|---|---|---|---|---|---|---|"]
for o in outputs:
    lines.append(f"| L{o['l']}H{o['h']} | {o['x_name']} -> {o['y_name']} | {o['locked']} | {o['tau']:.1f} | {o['pred']['full']:.3g} | "
                 f"{o['pred']['diag']:.3g} | {o['pred']['tau']:.3g} | {o['dL_whole_mean']:.4f} ({o['dL_whole_se'] or 0:.4f}) | {o['dL_stop_mean']:.4f} |")
open(f"{R}/table.md", "w").write("\n".join(lines) + "\n")
print(json.dumps({k: out[k] for k in ("accuracy", "boot", "conditions")}, indent=1))
