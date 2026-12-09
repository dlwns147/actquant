"""E-0072 analysis (finalize): items 1-4 of the prereg and the three decision conditions.
usage: analysis.py <results dir with raw/*.jsonl> [--reuse <E-0067 raw dir>] [--anchor <anchor.json>]
- arms: E-0072's {rtn6, weyl6, rtn7, weyl7, rtn6a, weyl6a} from <dir>/raw, + {fp, pace48, gga+pw-rtn} reused from
  E-0067's dev outputs (same 100 ids, same sampler / scorer / cap 8192).
- caps: the E-0072 runs' cap and 4096 below it: an output is re-scored at a lower cap by truncating its ids (exact for a
  causal decoder with per-item seeded draws: E-0067 analysis.py rule).
- loop: capped AND repeat_ratio (8-gram repeats, hybridquant) of the last 1024 generated ids >= 0.5.
- pairs: paired differences with discordance counts.
- conditions (prereg 'Decision after it'):
  (a) weyl6a acc >= fp acc - 0.05 at a cap AND weyl6a bits/value < pace48's 6.4375;
  (b) the 2x2 {dynamic, anchored} x {rtn, weyl} at 6 b: scale term = max over rounding of |acc diff| or |cap diff|
      between anchored and dynamic >= 0.05, AND rounding term = max over scale of the same for weyl - rtn >= 0.05;
  (c) GPU-h for 300 items x arms at cap 16384 <= 64 (projection below).
- GPU-h projection: per arm the 100-item lockstep batch's clock (elapsed at every 512 steps); block time fitted
  linearly in the step index over the run and extrapolated to 16384 steps; 300 items = 3 batches. E-0067 arms (no
  clock): 8K wall x (the E-0072 arms' median ratio of projected 16K time / 8K time).
Writes <dir>/per_unit.jsonl, metrics.json, table.md."""
import argparse, json, math, os
import numpy as np
import torch
from transformers import AutoTokenizer
from hybridquant.eval import repeat_ratio
import scorer as S

NEW = ["rtn6", "weyl6", "rtn7", "weyl7", "rtn6a", "weyl6a"]
OLD = ["fp", "pace48", "gga+pw-rtn"]
PAIRS = [("weyl6", "rtn6"), ("weyl7", "rtn7"), ("weyl6a", "rtn6a"), ("rtn6a", "rtn6"), ("weyl6a", "weyl6"),
         ("rtn7", "rtn6"), ("weyl7", "weyl6"), ("fp", "rtn6"), ("fp", "weyl6"), ("fp", "rtn7"), ("fp", "weyl7"),
         ("fp", "rtn6a"), ("fp", "weyl6a"), ("pace48", "weyl6a"), ("gga+pw-rtn", "weyl6a"), ("pace48", "rtn6")]
PACE_BITS = 6.4375
p = argparse.ArgumentParser()
p.add_argument("dir")
p.add_argument("--reuse", default="/SSD/actquant_rloop/work/rloop/experiments/E-0067/results/raw")
p.add_argument("--anchor", default=None)
p.add_argument("--n300", type=int, default=300)
a = p.parse_args()
tok = AutoTokenizer.from_pretrained(os.environ["M4B"])
dec = lambda x: tok.decode(x, skip_special_tokens=False)
rows, info = {}, {}
for arm in NEW + OLD:
    f = f"{a.dir}/raw/{arm}.jsonl" if arm in NEW else f"{a.reuse}/{arm}.jsonl"
    if os.path.exists(f) and os.path.exists(f.replace(".jsonl", ".info.json")):
        rows[arm] = {r["idx"]: r for r in map(json.loads, open(f))}
        info[arm] = json.load(open(f.replace(".jsonl", ".info.json")))
new = [x for x in NEW if x in rows]
arms = [x for x in NEW + OLD if x in rows]
ids = sorted(set.intersection(*[set(rows[x]) for x in new]))
assert all(set(ids) <= set(rows[x]) for x in arms), "reused arms miss ids"
top = min(info[x]["cap"] for x in new)
caps = {f"{top // 1024}K": top} | ({"4K": 4096} if top > 4096 else {})
res = {"n": len(ids), "ids": ids, "caps": caps, "per_arm": {}, "pairs": {}, "conditions": {}}
out = {c: {x: {} for x in arms} for c in caps}
for c, cv in caps.items():
    for x in arms:
        for i in ids:
            r = rows[x][i]
            if info[x]["cap"] == cv:
                s = {k: r[k] for k in ("correct", "ftype", "hit_cap", "n_tokens")}; g = r["ids"]
            else:
                g = r["ids"][:cv]
                s = S.score_ids(g, r["gold"], cv, dec); s = {k: s[k] for k in ("correct", "ftype", "hit_cap", "n_tokens")}
            s["rr_last1024"] = repeat_ratio(g[-1024:])
            s["loop"] = bool(s["hit_cap"] and s["rr_last1024"] >= 0.5)
            out[c][x][i] = s
        v = out[c][x]
        ft = {}
        for s in v.values():
            ft[s["ftype"]] = ft.get(s["ftype"], 0) + 1
        res["per_arm"][f"{c}|{x}"] = {"acc": np.mean([s["correct"] for s in v.values()]),
                                      "cap_rate": np.mean([s["hit_cap"] for s in v.values()]),
                                      "loop_rate": np.mean([s["loop"] for s in v.values()]),
                                      "mean_tokens": np.mean([s["n_tokens"] for s in v.values()]),
                                      "ftypes": ft,
                                      "rr_last1024_mean": np.mean([s["rr_last1024"] for s in v.values()]),
                                      "margin_median_mean": np.mean([rows[x][i]["margin_median"] for i in ids]),
                                      "low_margin_frac_mean": np.mean([rows[x][i]["low_margin_frac"] for i in ids]),
                                      "ent_last256_mean": np.mean([rows[x][i]["ent_last256"] for i in ids])}
    for hi, lo in PAIRS:
        if hi not in rows or lo not in rows:
            continue
        d = np.array([out[c][hi][i]["correct"] - out[c][lo][i]["correct"] for i in ids], float)
        dc = np.array([out[c][hi][i]["hit_cap"] - out[c][lo][i]["hit_cap"] for i in ids], float)
        n = len(d); se = d.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
        res["pairs"][f"{c}|{hi} - {lo}"] = {"diff": d.mean(), "only_hi": int((d > 0).sum()), "only_lo": int((d < 0).sum()),
                                            "cap_diff": dc.mean(), "se": se, "se_at_300": se * math.sqrt(n / a.n300)}
# bytes
bits = {}
for x in arms:
    m = info[x].get("measured") or info[x].get("bytes_measured") or info[x].get("bytes") or {}
    bits[x] = m.get("bits_per_value", m.get("bits_per_value_state"))
bits["fp"] = 16.0
res["bits"] = bits
res["bits_note"] = {"gga+pw-rtn": "E-0067 measured state bits 4.747 (old state only); E-0067 formula with the PW queue: 5.78",
                    "anchored": "+ model-wide per-head fp32 scale / int16 zero constants (const_bytes_model_wide), not per sequence"}
# conditions
pa = lambda c, x, k="acc": res["per_arm"].get(f"{c}|{x}", {}).get(k, float("nan"))
ca = {}
for c in caps:
    ca[c] = {"fp_acc": pa(c, "fp"), "weyl6a_acc": pa(c, "weyl6a"), "gap": pa(c, "fp") - pa(c, "weyl6a"),
             "weyl6a_bits": bits.get("weyl6a"), "pace48_bits": PACE_BITS,
             "met": bool(pa(c, "weyl6a") >= pa(c, "fp") - 0.05 and (bits.get("weyl6a") or 99) < PACE_BITS)}
res["conditions"]["a"] = {"by_cap": ca, "met": any(v["met"] for v in ca.values())}
cb = {}
for c in caps:
    term = lambda x, y: max(abs(pa(c, x) - pa(c, y)), abs(pa(c, x, "cap_rate") - pa(c, y, "cap_rate")))
    scale = {"rtn: rtn6a vs rtn6": term("rtn6a", "rtn6"), "weyl: weyl6a vs weyl6": term("weyl6a", "weyl6")}
    rnd = {"dynamic: weyl6 vs rtn6": term("weyl6", "rtn6"), "anchored: weyl6a vs rtn6a": term("weyl6a", "rtn6a")}
    cb[c] = {"scale_term": scale, "rounding_term": rnd,
             "met": bool(max(scale.values()) >= 0.05 and max(rnd.values()) >= 0.05)}
res["conditions"]["b"] = {"by_cap": cb, "met": any(v["met"] for v in cb.values())}
# throughput / GPU-h
gh, ratios = {}, []
for x in new:
    b = info[x]["batches"][0]
    ck = np.array(b.get("clock", []), float)
    w8 = sum(bb["wall_s"] for bb in info[x]["batches"])
    if len(ck) >= 4:
        st, tt = ck[:, 0], ck[:, 1]
        blk = np.diff(tt) / np.diff(st)                         # s per step in each 512-step block
        mid = (st[1:] + st[:-1]) / 2
        k, c0 = np.polyfit(mid, blk, 1)
        last = b["steps"]
        extra = sum(max(c0 + k * s, blk[-1]) for s in range(last, 16384))
        w16 = w8 + extra * len(info[x]["batches"])
        ratios.append(w16 / w8)
        gh[x] = {"wall_s_8K": w8, "s_per_step_first_block": float(blk[0]), "s_per_step_last_block": float(blk[-1]),
                 "fit_slope_s_per_step2": float(k), "steps": last, "proj_wall_s_16K_100": w16,
                 "gpu_h_300_16K": 3 * w16 / 3600, "tok_per_s": info[x]["tok_per_s"],
                 "peak_mem_GiB": max(bb["peak_mem_GiB"] for bb in info[x]["batches"])}
rmed = float(np.median(ratios)) if ratios else 2.0
for x in OLD:
    if x in info:
        w8 = info[x]["wall_s"]
        gh[x] = {"wall_s_8K": w8, "proj_ratio_16K_over_8K": rmed, "gpu_h_300_16K": 3 * w8 * rmed / 3600,
                 "tok_per_s": info[x]["tok_per_s"], "basis": "E-0067 wall (bs 100, GPU shared with 4 other jobs) x median ratio"}
res["throughput"] = gh
sets = {"2x2+fp+pace48+gga+pw (7 arms)": ["rtn6", "weyl6", "rtn6a", "weyl6a", "fp", "pace48", "gga+pw-rtn"],
        "all 9 arms of this check": NEW + OLD}
res["conditions"]["c"] = {k: {"gpu_h": sum(gh[x]["gpu_h_300_16K"] for x in v if x in gh),
                              "arms_present": [x for x in v if x in gh]} for k, v in sets.items()}
for v in res["conditions"]["c"].values():
    v["met"] = bool(v["gpu_h"] <= 64)
# scale drift (dynamic arms) and clip (anchored arms)
anc = torch.load(a.anchor) if a.anchor and os.path.exists(a.anchor) else None
drift = {}
for x in ("rtn6", "weyl6", "rtn7", "weyl7"):
    sl = info.get(x, {}).get("scale_log")
    if not sl:
        continue
    L = sorted({int(k.split(":")[0]) for k in sl}); T = sorted({int(k.split(":")[1]) for k in sl})
    s0 = {l: np.array(sl[f"{l}:0"]) for l in L if f"{l}:0" in sl}
    d = {}
    for t in T:
        r = np.concatenate([np.array(sl[f"{l}:{t}"]) / np.maximum(s0[l], 1e-12) for l in L if f"{l}:{t}" in sl and l in s0])
        d[t] = {"ratio_to_t0_q": np.quantile(r, [0, .1, .5, .9, 1]).tolist()}
        if anc is not None and x.endswith("6"):
            ra = np.concatenate([anc["scale"][l].numpy() / np.maximum(np.array(sl[f"{l}:{t}"]), 1e-12)
                                 for l in L if f"{l}:{t}" in sl])
            d[t]["anchored_over_dynamic_q"] = np.quantile(ra, [0, .1, .5, .9, 1]).tolist()
    drift[x] = d
res["scale_drift"] = drift
res["clip"] = {x: {k: v for k, v in info[x]["clip"].items() if k != "by_layer_head"} for x in ("rtn6a", "weyl6a")
               if x in info and "clip" in info[x]}
for x in res["clip"]:
    bl = info[x]["clip"]["by_layer_head"]
    allh = np.concatenate([np.array(v) for v in bl.values()])
    res["clip"][x]["per_head_q"] = np.quantile(allh, [0, .5, .9, .99, 1]).tolist()
    res["clip"][x]["heads_with_clip"] = int((allh > 0).sum()); res["clip"][x]["heads"] = int(allh.size)
with open(f"{a.dir}/per_unit.jsonl", "w") as f:
    for c in caps:
        for x in arms:
            for i in ids:
                s = out[c][x][i]
                for met, val in (("acc", float(s["correct"])), ("cap", float(s["hit_cap"])), ("loop", float(s["loop"])),
                                 ("tokens", float(s["n_tokens"]))):
                    f.write(json.dumps({"metric": met, "group": x, "unit": f"{c}:{i}", "value": val,
                                        "by": {"cap": c}}) + "\n")
json.dump(res, open(f"{a.dir}/metrics.json", "w"), indent=1, default=float)
Lt = ["| cap | arm | bits/value | acc | cap rate | loop rate | mean tokens | margin med | failure types |",
      "|---|---|---|---|---|---|---|---|---|"]
for k, v in res["per_arm"].items():
    c, x = k.split("|")
    Lt.append(f"| {c} | {x} | {bits.get(x) or float('nan'):.4f} | {v['acc']:.3f} | {v['cap_rate']:.3f} | {v['loop_rate']:.3f} | "
              f"{v['mean_tokens']:.0f} | {v['margin_median_mean']:.3f} | {v['ftypes']} |")
Lt += ["", "| cap | pair | acc diff | only hi / only lo | cap diff | SE(n) |", "|---|---|---|---|---|---|"]
for k, v in res["pairs"].items():
    c, pr = k.split("|")
    Lt.append(f"| {c} | {pr} | {v['diff']:+.3f} | {v['only_hi']} / {v['only_lo']} | {v['cap_diff']:+.3f} | {v['se']:.3f} |")
open(f"{a.dir}/table.md", "w").write("\n".join(Lt) + "\n")
print("\n".join(Lt))
print(json.dumps({"conditions": res["conditions"], "clip": res["clip"]}, default=float, indent=1))
