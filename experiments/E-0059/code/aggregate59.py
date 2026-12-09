"""E-0059 aggregation: rows_<task>.jsonl in --dir -> per_unit.jsonl, metrics.json, summary.json, tables.md.

per_unit: one line per (item, arm, metric) with metric in {correct, wrong_record}, group = arm, unit = pid,
by = {task, decile}. summary.json / tables.md: (3) per arm x task accuracy, wrong-record rate, malformed rate,
resident bytes; per depth decile; (4) base-to-ref gap with paired discordant counts (ref-only / base-only correct);
(5) discordant pairs spike-vs-fisher, spike-vs-rand, fisher-vs-rand, recovery of each restore arm, and the Jaccard
of the fisher rows with the spike rows (from --arms-file); (6) seconds per item per arm and task, Fisher cost,
projected verdict n (>= 40 spike-vs-fisher discordant pairs and SE of the recovery difference <= 0.05) and GPU-h.
"""
import argparse
import collections
import json
import math
import os
import statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--arms-file", default=None)
ap.add_argument("--fisher-cost", default=None)
ap.add_argument("--sanity", default=None)
ap.add_argument("--base", default="base3")
a = ap.parse_args()
rows = []
for t in ("mkniah16k", "lookup8k"):
    p = os.path.join(a.dir, f"rows_{t}.jsonl")
    if os.path.exists(p):
        rows += [json.loads(x) for x in open(p)]
# one row per (pid, arm): last write wins (resumable runs append)
R = {}
for r in rows:
    R[(r["pid"], r["arm"])] = r
rows = list(R.values())
TASKS = sorted({r["task"] for r in rows})
ARMS = [x for x in ("bf16", "ref", "base3", "base2", "spike", "fisher", "rand") if any(r["arm"] == x for r in rows)]
A = json.load(open(a.arms_file)) if a.arms_file else None
with open(os.path.join(a.dir, "per_unit.jsonl"), "w") as f:
    for r in sorted(rows, key=lambda r: (r["task"], r["pid"], r["arm"])):
        for m in ("correct", "wrong_record"):
            f.write(json.dumps(dict(metric=m, group=r["arm"], unit=r["pid"], value=r[m],
                                    by=dict(task=r["task"], decile=r["decile"]))) + "\n")
by = collections.defaultdict(dict)
for r in rows:
    by[(r["task"], r["arm"])][r["pid"]] = r


def acc(t, arm, key="correct"):
    d = by.get((t, arm), {})
    return (sum(x[key] for x in d.values()) / len(d)) if d else None


def disc(t, x, y):
    """(# x correct & y wrong, # y correct & x wrong, n paired)."""
    dx, dy = by.get((t, x), {}), by.get((t, y), {})
    common = set(dx) & set(dy)
    for p in common:
        assert dx[p]["ids_sha"] == dy[p]["ids_sha"], p
    return (sum(dx[p]["correct"] and not dy[p]["correct"] for p in common),
            sum(dy[p]["correct"] and not dx[p]["correct"] for p in common), len(common))


S = {"tasks": TASKS, "arms": ARMS, "n_rows": len(rows)}
t3 = {}
for t in TASKS:
    for arm in ARMS:
        d = by.get((t, arm), {})
        if not d:
            continue
        ft = collections.Counter(x["ftype"] for x in d.values())
        sub = collections.Counter(x["subtype"] for x in d.values() if x["subtype"])
        dec = collections.defaultdict(list)
        for x in d.values():
            dec[x["decile"]].append(x["correct"])
        t3[f"{t}|{arm}"] = dict(n=len(d), acc=acc(t, arm), wrong_record=acc(t, arm, "wrong_record"),
                                malformed=ft["malformed"] / len(d), subtypes=dict(sub),
                                margin_mean=st.mean(x["margin"] for x in d.values()),
                                margin_median=st.median(x["margin"] for x in d.values()),
                                n_gen_mean=st.mean(x["n_gen"] for x in d.values()),
                                cap_hits=sum(x["stop"] == "cap" for x in d.values()),
                                by_decile={k: [sum(v), len(v)] for k, v in sorted(dec.items())},
                                sec_mean=st.mean(x["sec"] for x in d.values()),
                                sec_prefill_mean=st.mean(x["sec_prefill"] for x in d.values()))
S["table3_accuracy"] = t3
S["resident_bytes"] = None
if a.sanity and os.path.exists(a.sanity):
    sb = json.load(open(a.sanity))["bytes"]
    S["resident_bytes"] = dict(bf16=sb["bf16_bytes"], ref=sb["ref_bytes"], base=sb["base_bytes"],
                               **{k: sb["base_bytes"] + v for k, v in sb["extra"].items()})
t4 = {}
for t in TASKS:
    for b in ("base3", "base2"):
        if (t, b) in by and (t, "ref") in by:
            x, y, n = disc(t, "ref", b)
            t4[f"{t}|{b}"] = dict(gap_pp=100 * (acc(t, "ref") - acc(t, b)), ref_only=x, base_only=y, n=n)
    if (t, "bf16") in by and (t, "ref") in by:
        x, y, n = disc(t, "bf16", "ref")
        t4[f"{t}|bf16_vs_ref"] = dict(diff_pp=100 * (acc(t, "bf16") - acc(t, "ref")), bf16_only=x, ref_only=y, n=n)
S["table4_gap"] = t4
t5 = {}
B = a.base
for t in TASKS:
    for x, y in (("spike", "fisher"), ("spike", "rand"), ("fisher", "rand")):
        if (t, x) in by and (t, y) in by:
            u, v, n = disc(t, x, y)
            t5[f"{t}|{x}_vs_{y}"] = dict(x_only=u, y_only=v, discordant=u + v, n=n)
    if (t, B) in by and (t, "ref") in by:
        gap = acc(t, "ref") - acc(t, B)
        for arm in ("spike", "fisher", "rand"):
            if (t, arm) in by:
                t5[f"{t}|recovery_{arm}"] = (acc(t, arm) - acc(t, B)) / gap if gap else None
if A:
    t5["jaccard_fisher_vs_spike_rows"] = A["jaccard_fisher_vs_spike_rows"]
    t5["n_overlap_rows"] = A["n_overlap"]
    t5["fisher_mass_share_spike_tensors"] = A["fisher_mass_share_spike_tensors"]
    t5["fisher_rows_by_kind"] = A["fisher_rows_by_kind"]
S["table5_restore"] = t5
t6 = {"sec_per_item": {f"{t}|{arm}": t3[f"{t}|{arm}"]["sec_mean"] for t in TASKS for arm in ARMS
                       if f"{t}|{arm}" in t3}}
if a.fisher_cost and os.path.exists(a.fisher_cost):
    fc = json.load(open(a.fisher_cost))
    t6["fisher"] = dict(n_prompts=fc["n_prompts"], sec_total=fc["sec_total"], sec_per_prompt=fc["sec_per_prompt"],
                        peak_gb=fc["peak_gb"], weights=fc["weights"])
proj = {}
for t in TASKS:
    k = f"{t}|spike_vs_fisher"
    if k in t5 and (t, B) in by and (t, "ref") in by:
        dr = t5[k]["discordant"] / t5[k]["n"]
        gap = acc(t, "ref") - acc(t, B)
        n40 = math.ceil(40 / dr) if dr > 0 else None
        nse = math.ceil(dr / (0.05 * gap) ** 2) if dr > 0 and gap > 0 else None
        n = max(x for x in (n40, nse) if x is not None) if (n40 or nse) else None
        sec = sum(t3[f"{t}|{arm}"]["sec_mean"] for arm in ("ref", B, "spike", "fisher", "rand") if f"{t}|{arm}" in t3)
        proj[t] = dict(discordant_rate=dr, gap=gap, n_for_40_discordant=n40, n_for_se_0_05=nse, n_projected=n,
                       sec_per_item_all5_arms=sec, gpu_h=(n * sec / 3600) if n else None)
t6["projection"] = proj
S["table6_cost"] = t6
json.dump(S, open(os.path.join(a.dir, "summary.json"), "w"), indent=1)
met = {f"{m}|{arm}|{t}": acc(t, arm, m) for m in ("correct", "wrong_record") for t in TASKS for arm in ARMS
       if (t, arm) in by}
json.dump(met, open(os.path.join(a.dir, "metrics.json"), "w"), indent=1)

# tables.md
L = ["(3) accuracy per arm and task (n, acc, wrong_record, malformed, margin median, mean generated tokens, s/item)", "",
     "| task | arm | n | acc | wrong_rec | malformed | margin med | n_gen | s/item |", "|---|---|---|---|---|---|---|---|---|"]
for k, v in t3.items():
    t, arm = k.split("|")
    L.append(f"| {t} | {arm} | {v['n']} | {v['acc']:.2f} | {v['wrong_record']:.2f} | {v['malformed']:.2f} | "
             f"{v['margin_median']:.2f} | {v['n_gen_mean']:.1f} | {v['sec_mean']:.2f} |")
L += ["", "(3b) accuracy by needle depth decile (correct / n)", "",
      "| task | arm | " + " | ".join(f"d{i}" for i in range(10)) + " |", "|---|---|" + "---|" * 10]
for k, v in t3.items():
    t, arm = k.split("|")
    L.append(f"| {t} | {arm} | " + " | ".join(
        (f"{v['by_decile'][i][0]}/{v['by_decile'][i][1]}" if i in v["by_decile"] else "-") for i in range(10)) + " |")
if S["resident_bytes"]:
    L += ["", "resident decoder-linear weight bytes: " + ", ".join(f"{k} {v / 2**20:.1f} MiB"
                                                                  for k, v in S["resident_bytes"].items())]
L += ["", "(4) base-to-ref gap and paired discordant counts", ""]
for k, v in t4.items():
    L.append(f"- {k}: {json.dumps(v)}")
L += ["", "(5) restore arms: discordant pairs, recovery, row overlap", ""]
for k, v in t5.items():
    L.append(f"- {k}: {json.dumps(v)}")
L += ["", "(6) cost and projection", ""]
for k, v in t6.items():
    L.append(f"- {k}: {json.dumps(v)}")
open(os.path.join(a.dir, "tables.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
