"""E-0063 finalize: dev_<arm>.jsonl + .info.json in a results dir -> per_unit.jsonl, outputs.jsonl, metrics.json, table.md.
usage: python finalize.py <results_dir> [run ids ...]   (writes finalize.done listing the run ids when given)"""
import json, os, sys, glob
import numpy as np

R = sys.argv[1]
ARMS = ["rtn8", "weyl8", "ef8", "ef62", "pace48", "weyl644"]
pu, outs, met = [], [], {"arms": {}}
for arm in ARMS:
    f = os.path.join(R, f"dev_{arm}.jsonl")
    if not os.path.exists(f):
        continue
    rows = [json.loads(l) for l in open(f) if l.strip()]
    info = json.load(open(f.replace(".jsonl", ".info.json")))
    for r in rows:
        for m, v in (("acc", float(r["correct"])), ("acc_stored", float(r["correct_stored"])),
                     ("cap_hit", float(r["hit_budget"])), ("n_tokens", float(r["n_tokens"]))):
            pu.append({"metric": m, "group": arm, "unit": r["idx"], "value": v, "split": "dev", "by": {"arm": arm}})
        outs.append({k: r[k] for k in r})
    ft = {}
    for r in rows:
        # loop: 8-gram repeat ratio > 0.5 (degenerate repetition); rows cut short by a model-emitted pad token
        # (<|endoftext|>, E-0054's cut rule) are not cap hits even if the decoder ran on
        k = r["ftype"] + ("+loop" if r["repeat_ratio"] > 0.5 else "")
        ft[k] = ft.get(k, 0) + 1
    met["arms"][arm] = {"n": len(rows), "acc": float(np.mean([r["correct"] for r in rows])),
                        "acc_stored": float(np.mean([r["correct_stored"] for r in rows])),
                        "cap_rate": float(np.mean([r["hit_budget"] for r in rows])),
                        "tok_median": float(np.median([r["n_tokens"] for r in rows])),
                        "ent_mean": float(np.mean([r["ent_mean"] for r in rows])),
                        "margin_median": float(np.median([r["margin_median"] for r in rows])),
                        "repeat_ratio_mean": float(np.mean([r["repeat_ratio"] for r in rows])),
                        "ftypes": ft, "measured": {k: v for k, v in info.get("measured", {}).items() if k != "per_layer_bits"},
                        "tok_per_s": info["tok_per_s"], "wall_s": info["wall_s"], "bs": info["bs"],
                        "gpu_h_300_items": info["gpu_h_300_items"], "batches": info["batches"]}
# paired differences vs rtn8 (descriptive; no win/kill rows in this feasibility prereg)
def boot(a, b, n=10000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    i = np.random.default_rng(0).integers(0, len(a), (n, len(a)))
    d = (a[i] - b[i]).mean(1)
    return float((a - b).mean()), [float(np.quantile(d, .025)), float(np.quantile(d, .975))]
acc = {arm: {u["unit"]: u["value"] for u in pu if u["group"] == arm and u["metric"] == "acc"} for arm in met["arms"]}
met["paired_vs_rtn8"] = {}
for arm in met["arms"]:
    if arm != "rtn8" and "rtn8" in acc:
        ids = sorted(set(acc[arm]) & set(acc["rtn8"]))
        if ids:
            d, ci = boot([acc[arm][i] for i in ids], [acc["rtn8"][i] for i in ids])
            met["paired_vs_rtn8"][arm] = {"n": len(ids), "diff": d, "ci95": ci}
with open(os.path.join(R, "per_unit.jsonl"), "w") as f:
    f.writelines(json.dumps(x) + "\n" for x in pu)
with open(os.path.join(R, "outputs.jsonl"), "w") as f:
    f.writelines(json.dumps(x) + "\n" for x in outs)
json.dump(met, open(os.path.join(R, "metrics.json"), "w"), indent=1)
lines = ["| arm | n | acc (capped wrong) | acc stored | cap hits | median tokens | measured bits/value | basis | tok/s | wall s | GPU-h for 300 items |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
for arm, m in met["arms"].items():
    me = m["measured"]
    lines.append(f"| {arm} | {m['n']} | {m['acc']:.3f} | {m['acc_stored']:.3f} | {m['cap_rate']:.3f} | {m['tok_median']:.0f} | "
                 f"{me.get('bits_per_value', float('nan')):.4f} | {me.get('basis', '-')[:40]} | {m['tok_per_s']:.1f} | "
                 f"{m['wall_s']:.0f} | {m['gpu_h_300_items']:.2f} |")
open(os.path.join(R, "table.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines)); print(json.dumps(met["paired_vs_rtn8"], indent=1))
if len(sys.argv) > 2:
    open(os.path.join(R, "finalize.done"), "w").write("\n".join(sys.argv[2:]) + "\n")
