"""E-0074 analysis (finalize): per decode mode (greedy / sample) and arm: accuracy, cap rate, cap_open_think rate,
tokens, failure types, by subject and level; paired discordances (F vs gpw, F vs S, and the rest vs U / bf16) with the
SE at n and the projected 95% half-width at 300 items (1.96 sd(d) / sqrt(300)); cost per arm (wall of the lockstep
batch) and projected GPU-h for 300 items x arms at 8K (3 batches of 100) and 16K (x2 steps: lower bound); the three
decision conditions. usage: analysis.py <results dir with raw/<decode>/<arm>.jsonl> -> per_unit.jsonl, metrics.json,
table.md, outputs.jsonl"""
import argparse, json, math, os
import numpy as np

ARMS = ["bf16", "U", "F", "S", "gpw"]
PAIRS = [("F", "gpw"), ("F", "S"), ("F", "U"), ("S", "U"), ("gpw", "U"), ("bf16", "U"), ("bf16", "F"), ("bf16", "gpw")]
p = argparse.ArgumentParser()
p.add_argument("dir")
p.add_argument("--n300", type=int, default=300)
a = p.parse_args()
R = a.dir
res = {"modes": {}, "conditions": {}, "cost": {}}
pu = open(f"{R}/per_unit.jsonl", "w"); oj = open(f"{R}/outputs.jsonl", "w")
md = ["# E-0074 dev tables (MATH TRAIN dev, Qwen3.5-4B thinking, cap 8192)\n"]
for mode in ("greedy", "sample"):
    rows, info = {}, {}
    for arm in ARMS:
        fn = f"{R}/raw/{mode}/{arm}.jsonl"
        if os.path.exists(fn) and os.path.exists(fn.replace(".jsonl", ".info.json")):
            rows[arm] = {r["idx"]: r for r in map(json.loads, open(fn))}
            info[arm] = json.load(open(fn.replace(".jsonl", ".info.json")))
    if not rows:
        continue
    arms = [x for x in ARMS if x in rows]
    ids = sorted(set.intersection(*[set(rows[x]) for x in arms]))
    M = {"n": len(ids), "per_arm": {}, "pairs": {}, "by_subject": {}, "by_level": {}}
    md.append(f"\n## {mode} (n = {len(ids)})\n\n| arm | bytes b/v | acc | cap rate | cap_open_think | mean tokens | median margin | failure types | wall s |\n|---|---|---|---|---|---|---|---|---|")
    for x in arms:
        v = [rows[x][i] for i in ids]
        ft = {}
        for r in v:
            ft[r["ftype"]] = ft.get(r["ftype"], 0) + 1
        bpv = info[x].get("bytes_formula", {}).get("bits_per_value", 16.0)
        st = {"acc": float(np.mean([r["correct"] for r in v])), "cap_rate": float(np.mean([r["hit_cap"] for r in v])),
              "cap_open_think": float(np.mean([r["ftype"] == "cap_open_think" for r in v])),
              "mean_tokens": float(np.mean([r["n_tokens"] for r in v])), "ftypes": ft, "bits_per_value": bpv,
              "gold_boxed_in_think_when_capped": int(sum(r["gold_boxed_in_think"] for r in v if r["hit_cap"])),
              "margin_median_mean": float(np.mean([r["margin_median"] for r in v])),
              "low_margin_frac_mean": float(np.mean([r["low_margin_frac"] for r in v])),
              "ent_last256_mean": float(np.mean([r["ent_last256"] for r in v])),
              "repeat_ratio_mean": float(np.mean([r["repeat_ratio"] for r in v])),
              "wall_s": info[x]["wall_s"], "steps": info[x]["batches"][0]["steps"],
              "s_per_step": info[x]["wall_s"] / max(1, sum(b["steps"] for b in info[x]["batches"])),
              "peak_GiB": max(b["peak_mem_GiB"] for b in info[x]["batches"]), "bs": info[x]["bs"],
              "bytes_measured": info[x].get("bytes_measured")}
        M["per_arm"][x] = st
        md.append(f"| {x} | {bpv:.3f} | {st['acc']:.2f} | {st['cap_rate']:.2f} | {st['cap_open_think']:.2f} | {st['mean_tokens']:.0f} | {st['margin_median_mean']:.2f} | {', '.join(f'{k} {n}' for k, n in sorted(ft.items(), key=lambda t: -t[1]))} | {st['wall_s']:.0f} |")
        for key, fld in (("by_subject", "subject"), ("by_level", "level")):
            for lv in sorted({r[fld] for r in v}):
                vv = [r for r in v if r[fld] == lv]
                M[key].setdefault(lv, {})[x] = {"n": len(vv), "acc": float(np.mean([r["correct"] for r in vv])),
                                                "cap_open_think": float(np.mean([r["ftype"] == "cap_open_think" for r in vv]))}
        for r in v:
            by = {"decode": mode, "subject": r["subject"], "level": r["level"]}
            u = f"{mode}:{r['idx']}"
            for met, val in (("acc", float(r["correct"])), ("cap_open_think", float(r["ftype"] == "cap_open_think")),
                             ("tokens", float(r["n_tokens"]))):
                pu.write(json.dumps({"metric": met, "group": x, "unit": u, "value": val, "by": by}) + "\n")
            oj.write(json.dumps({"decode": mode, "arm": x, **{k: r[k] for k in r if k != "ids"},
                                 "traces": f"raw/{mode}/{x}.traces.npz"}) + "\n")
    md.append("\n| pair | metric | diff | only hi / only lo | SE(n) | 95% half-width at 300 |\n|---|---|---|---|---|---|")
    for hi, lo in PAIRS:
        if hi not in rows or lo not in rows:
            continue
        for met, fn in (("acc", lambda r: float(r["correct"])), ("cap_open_think", lambda r: float(r["ftype"] == "cap_open_think"))):
            d = np.array([fn(rows[hi][i]) - fn(rows[lo][i]) for i in ids])
            n = len(d); sd = d.std(ddof=1) if n > 1 else float("nan")
            pr = {"diff": float(d.mean()), "only_hi": int((d > 0).sum()), "only_lo": int((d < 0).sum()), "n": n,
                  "se_n": float(sd / math.sqrt(n)), "sd": float(sd), "hw95_300": float(1.96 * sd / math.sqrt(a.n300))}
            M["pairs"][f"{hi}-{lo}|{met}"] = pr
            md.append(f"| {hi} - {lo} | {met} | {pr['diff']:+.2f} | {pr['only_hi']} / {pr['only_lo']} | {pr['se_n']:.3f} | {pr['hw95_300']:.3f} |")
    md.append("\n| subject | n | " + " | ".join(f"{x} acc / cot" for x in arms) + " |\n|---|---|" + "---|" * len(arms))
    for lv, d in M["by_subject"].items():
        md.append(f"| {lv} | {d[arms[0]]['n']} | " + " | ".join(f"{d[x]['acc']:.2f} / {d[x]['cap_open_think']:.2f}" for x in arms) + " |")
    md.append("\n| level | n | " + " | ".join(f"{x} acc / cot" for x in arms) + " |\n|---|---|" + "---|" * len(arms))
    for lv, d in M["by_level"].items():
        md.append(f"| {lv} | {d[arms[0]]['n']} | " + " | ".join(f"{d[x]['acc']:.2f} / {d[x]['cap_open_think']:.2f}" for x in arms) + " |")
    res["modes"][mode] = M

# cost: GPU-h per 300 items per arm = 3 lockstep batches of 100 x the measured wall (cap 8K); 16K = 2 x (lower bound)
cost = {}
for mode, M in res["modes"].items():
    for x, st in M["per_arm"].items():
        scale = (8192 / max(1, st["steps"])) * (100 / st["bs"]) if st["steps"] < 8192 else 100 / st["bs"]
        g8 = st["wall_s"] * scale * 3 / 3600
        cost.setdefault(x, {})[mode] = {"wall_s": st["wall_s"], "s_per_step": st["s_per_step"], "gpu_h_300_8K": g8,
                                        "gpu_h_300_16K_lb": 2 * g8}
res["cost"] = cost
tot8 = {m: sum(c[m]["gpu_h_300_8K"] for c in cost.values() if m in c) for m in ("greedy", "sample")}
res["cost_total_5arms"] = {m: {"8K": tot8[m], "16K_lb": 2 * tot8[m]} for m in tot8 if tot8[m] > 0}
md.append("\n## Cost (per arm, lockstep bs 100, one RTX PRO 6000)\n\n| arm | mode | wall s | s/step | GPU-h 300 @8K | GPU-h 300 @16K (x2, lower bound) |\n|---|---|---|---|---|---|")
for x, c in cost.items():
    for m, v in c.items():
        md.append(f"| {x} | {m} | {v['wall_s']:.0f} | {v['s_per_step']:.3f} | {v['gpu_h_300_8K']:.2f} | {v['gpu_h_300_16K_lb']:.2f} |")
md.append(f"\nTotal 300 x 5 arms: {json.dumps(res['cost_total_5arms'])}")

for mode, M in res["modes"].items():
    P = M["pairs"]
    if "F-gpw|acc" not in P or "F-S|acc" not in P:
        continue
    ca = {"hw_F_gpw": P["F-gpw|acc"]["hw95_300"], "hw_F_S": P["F-S|acc"]["hw95_300"]}
    ca["met"] = ca["hw_F_gpw"] <= 0.03 and ca["hw_F_S"] <= 0.05
    cb = {"F_S_acc": P["F-S|acc"]["diff"], "F_S_cap_open_think": P["F-S|cap_open_think"]["diff"]}
    cb["met"] = abs(cb["F_S_acc"]) >= 0.04 or abs(cb["F_S_cap_open_think"]) >= 0.05
    t = res["cost_total_5arms"].get(mode, {})
    cc = {"gpu_h_8K": t.get("8K"), "gpu_h_16K_lb": t.get("16K_lb")}
    cc["met_8K"] = t.get("8K") is not None and t["8K"] <= 40
    cc["met_16K_lb"] = t.get("16K_lb") is not None and t["16K_lb"] <= 40
    res["conditions"][mode] = {"a": ca, "b": cb, "c": cc, "all_8K": ca["met"] and cb["met"] and cc["met_8K"]}
md.append("\n## Decision conditions\n\n```\n" + json.dumps(res["conditions"], indent=1) + "\n```")
json.dump(res, open(f"{R}/metrics.json", "w"), indent=1)
open(f"{R}/table.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
