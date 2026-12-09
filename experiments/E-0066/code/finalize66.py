"""E-0066 finalize: raw runs -> per-cap scores, per_unit.jsonl, outputs.jsonl, metrics.json, tables.md, examples.md.

usage: finalize66.py <results_dir> --caps 4096,8192,16384,32768 [--boot 10000]
Reads <results_dir>/raw/{model}_{cell}_{decoder}_{mode}.jsonl (+ .info.json, .traces.npz).
think runs are re-scored at every cap <= their max_new by truncation (score66); nothink runs at their max_new.
Per group (model, cell, decoder, mode, cap): accuracy, cap rate, median tokens to </think> (items that closed thinking
within the cap) and the closed fraction, loop rate (8-gram repeat ratio > 0.5), failure types, mean tokens, signal
summaries over the kept steps (median raw top1-top2 logit margin, mean entropy, mean log p of the chosen token),
wall-clock per 100 items at the cap (per-step clock; a batch costs the clock at step min(cap, its steps)).
Paired gaps (same model, mode, cap, same items): every 2B quantized cell - 2B bf16 sample; bf16 greedy - bf16 sample.
gap = mean(d), SE = sd(d, ddof 1) / sqrt(n), 95% CI = paired bootstrap percentile (seed 66001), z = gap / SE.
Decision (prereg): the smallest thinking cap at which BF16 caps <= 10% of items, provided the quantized gaps there
are >= 2 paired SE (|gap| >= 2 SE, all three 2B cells), and the protocol fits 64 GPU-h for 300 items x 6 arms; else
non-thinking mode."""
import argparse, glob, json, os, random, statistics
import numpy as np
from transformers import AutoTokenizer
import score66

ap = argparse.ArgumentParser()
ap.add_argument("res")
ap.add_argument("--caps", default="4096,8192,16384,32768")
ap.add_argument("--boot", type=int, default=10000)
ap.add_argument("--require_n", type=int, default=None)
a = ap.parse_args()
CAPS = [int(x) for x in a.caps.split(",")]
RAW = os.path.join(a.res, "raw")
tok = AutoTokenizer.from_pretrained(os.environ["M2B"])   # 2B and 4B share the Qwen3.5 tokenizer (checked below)
tok4 = AutoTokenizer.from_pretrained(os.environ["M4B"])
assert tok.get_vocab() == tok4.get_vocab()
dec = lambda x: tok.decode(x, skip_special_tokens=False)

runs = {}
for fn in sorted(glob.glob(os.path.join(RAW, "*.jsonl"))):
    m, c, d, mode = os.path.basename(fn)[:-6].split("_")
    rows = [json.loads(l) for l in open(fn)]
    info = json.load(open(fn.replace(".jsonl", ".info.json")))
    tr = np.load(fn.replace(".jsonl", ".traces.npz"))
    if a.require_n:
        assert len(rows) == a.require_n and info["n"] == a.require_n, (fn, len(rows))
    runs[(m, c, d, mode)] = (rows, info, tr)

groups, per_item = {}, {}
for (m, c, d, mode), (rows, info, tr) in runs.items():
    caps = [x for x in CAPS if x <= info["max_new"]] if mode == "think" else [info["max_new"]]
    for cap in caps:
        g = f"{m}_{c}_{d}_{mode}{cap}"
        its = {}
        for r in rows:
            s = score66.score(r["ids"], r["gold"], cap, mode, dec)
            n = s["n_tokens"]
            mg = tr[f"{r['idx']}_margin"][:n].astype(np.float32)
            en = tr[f"{r['idx']}_ent"][:n].astype(np.float32)
            pt = tr[f"{r['idx']}_ptok"][:n].astype(np.float64)
            body = s["ids"][:-1] if s["stopped"] else s["ids"]
            txt = dec(body)
            its[r["idx"]] = {"idx": r["idx"], "gold": r["gold"], "correct": bool(s["correct"]), "ftype": s["ftype"],
                             "hit_cap": bool(s["hit_cap"]), "loop": bool(s["loop"]), "repeat_ratio": s["repeat_ratio"],
                             "n_tokens": n, "think_end_pos": s["think_end_pos"], "think_closed": s["think_closed"],
                             "answer": s["answer"], "answer_any": s["answer_any"],
                             "margin_median": float(np.median(mg)) if n else None,
                             "ent_mean": float(en.mean()) if n else None,
                             "logp_tok_mean": float(np.log(np.clip(pt, 1e-30, 1)).mean()) if n else None,
                             "text_head": txt[:300], "text_tail": txt[-400:]}
        per_item[g] = its
        v = list(its.values())
        N = len(v)
        te = [x["think_end_pos"] for x in v if x["think_end_pos"] is not None] if mode == "think" else []
        ft = {}
        for x in v:
            k = x["ftype"] + ("+loop" if x["loop"] else "")
            ft[k] = ft.get(k, 0) + 1
        wall = 0.0
        for b in info["batches"]:
            ck = b["clock"]
            wall += ck[min(cap, len(ck)) - 1] if ck else b["wall_s"]
        groups[g] = {"model": m, "cell": c, "decoder": d, "mode": mode, "cap": cap, "n": N,
                     "acc": sum(x["correct"] for x in v) / N, "cap_rate": sum(x["hit_cap"] for x in v) / N,
                     "loop_rate": sum(x["loop"] for x in v) / N,
                     "think_closed_rate": (len(te) / N) if mode == "think" else None,
                     "median_tokens_to_think_end": (statistics.median(te) if te else None),
                     "mean_tokens": sum(x["n_tokens"] for x in v) / N,
                     "median_tokens": statistics.median(x["n_tokens"] for x in v),
                     "ftypes": ft,
                     "margin_median_mean": float(np.mean([x["margin_median"] for x in v if x["margin_median"] is not None])),
                     "ent_mean": float(np.mean([x["ent_mean"] for x in v if x["ent_mean"] is not None])),
                     "logp_tok_mean": float(np.mean([x["logp_tok_mean"] for x in v if x["logp_tok_mean"] is not None])),
                     "wall_s_per_run": wall, "items_per_run": N, "bs": info["bs"],
                     "gpu_h_per_300": wall * (300 / N) / 3600,
                     "peak_mem_GiB": max(b["peak_mem_GiB"] for b in info["batches"])}


def paired(ga, gb, seed=66001):
    A, B = per_item[ga], per_item[gb]
    ids = sorted(set(A) & set(B))
    assert ids and len(ids) == len(A) == len(B), (ga, gb)
    d = [int(A[i]["correct"]) - int(B[i]["correct"]) for i in ids]
    n = len(d)
    gap = sum(d) / n
    se = statistics.stdev(d) / n ** 0.5 if n > 1 else float("nan")
    rng = random.Random(seed)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(a.boot))
    lo, hi = bs[int(0.025 * a.boot)], bs[int(0.975 * a.boot) - 1]
    wins = sum(x == 1 for x in d); losses = sum(x == -1 for x in d)
    return {"arm": ga, "ref": gb, "n": n, "gap": gap, "se": se, "ci95": [lo, hi],
            "z": (gap / se) if se and se > 0 else None, "arm_only_correct": wins, "ref_only_correct": losses}


gaps = {}
for g, s in groups.items():
    ref = f"{s['model']}_bf16_sample_{s['mode']}{s['cap']}"
    if g != ref and ref in groups:
        gaps[g] = paired(g, ref)

# decision
dec_rows = []
think_caps = sorted({s["cap"] for s in groups.values() if s["mode"] == "think"})
for cap in think_caps:
    row = {"cap": cap}
    for m in ("2B", "4B"):
        k = f"{m}_bf16_sample_think{cap}"
        if k in groups:
            row[f"bf16_cap_rate_{m}"] = groups[k]["cap_rate"]
        kg = f"{m}_bf16_greedy_think{cap}"
        if kg in groups:
            row[f"bf16_greedy_cap_rate_{m}"] = groups[kg]["cap_rate"]
    qs = {c: gaps.get(f"2B_{c}_sample_think{cap}") for c in ("w3", "kv2", "rtn8")}
    row["gaps_2se"] = {c: (abs(q["gap"]) >= 2 * q["se"]) if q and q["se"] == q["se"] else None for c, q in qs.items()}
    cost = [groups[k]["gpu_h_per_300"] for k in groups if k.endswith(f"_think{cap}") and groups[k]["decoder"] == "sample"]
    row["gpu_h_6arms_300_max_of_measured"] = 6 * max(cost) if cost else None
    row["gpu_h_6arms_300_2B_bf16"] = 6 * groups[f"2B_bf16_sample_think{cap}"]["gpu_h_per_300"] \
        if f"2B_bf16_sample_think{cap}" in groups else None
    row["cap_ok_2B"] = row.get("bf16_cap_rate_2B", 1) <= 0.10
    row["cap_ok_4B"] = row.get("bf16_cap_rate_4B", 1) <= 0.10
    row["gaps_ok"] = all(v is True for v in row["gaps_2se"].values())
    row["cost_ok"] = row["gpu_h_6arms_300_max_of_measured"] is not None and row["gpu_h_6arms_300_max_of_measured"] <= 64
    dec_rows.append(row)


def pick(need_4b):
    for r in dec_rows:
        if r["cap_ok_2B"] and (r["cap_ok_4B"] or not need_4b) and r["gaps_ok"] and r["cost_ok"]:
            return f"think{r['cap']}"
    return "nothink"


nt = {c: gaps.get(f"2B_{c}_sample_nothink{s['cap']}") for c in ("w3", "kv2", "rtn8")
      for s in groups.values() if s["mode"] == "nothink"}
decision = {"rows": dec_rows, "chosen_2B_rule": pick(False), "chosen_2B_and_4B_rule": pick(True),
            "nothink_gaps_2se": {c: (abs(q["gap"]) >= 2 * q["se"]) if q else None for c, q in nt.items()}}

os.makedirs(a.res, exist_ok=True)
with open(os.path.join(a.res, "per_unit.jsonl"), "w") as f:
    for g, its in per_item.items():
        s = groups[g]
        by = {"model": s["model"], "cell": s["cell"], "decoder": s["decoder"], "mode": s["mode"], "cap": str(s["cap"])}
        for i, x in its.items():
            for met in ("correct", "hit_cap", "loop"):
                f.write(json.dumps({"metric": met, "group": g, "unit": str(i), "value": float(x[met]), "by": by}) + "\n")
with open(os.path.join(a.res, "outputs.jsonl"), "w") as f:
    for g, its in per_item.items():
        for i, x in its.items():
            f.write(json.dumps({"group": g, **x}) + "\n")
json.dump({"groups": groups, "gaps": gaps, "decision": decision, "caps": CAPS,
           "raw_runs": sorted("_".join(k) for k in runs)}, open(os.path.join(a.res, "metrics.json"), "w"), indent=1)

L = ["| group | n | acc | cap rate | loop rate | closed | med tok to </think> | med tok | margin med | ent | wall s/100 | GPU-h/300 | peak GiB |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
key = lambda g: (groups[g]["model"], groups[g]["mode"], groups[g]["cap"], groups[g]["cell"], groups[g]["decoder"])
for g in sorted(groups, key=key):
    s = groups[g]
    cl = "" if s["think_closed_rate"] is None else f"{s['think_closed_rate']:.2f}"
    L.append(f"| {g} | {s['n']} | {s['acc']:.3f} | {s['cap_rate']:.2f} | {s['loop_rate']:.2f} | "
             f"{cl} | "
             f"{s['median_tokens_to_think_end']} | {s['median_tokens']} | {s['margin_median_mean']:.2f} | {s['ent_mean']:.3f} | "
             f"{s['wall_s_per_run'] * 100 / s['n']:.0f} | {s['gpu_h_per_300']:.2f} | {s['peak_mem_GiB']:.1f} |")
L += ["", "Failure types (ftype[+loop]: count)", ""]
for g in sorted(groups, key=key):
    L.append(f"- {g}: " + ", ".join(f"{k} {v}" for k, v in sorted(groups[g]["ftypes"].items())))
L += ["", "| paired gap (arm - ref) | n | gap | SE | 95% CI (bootstrap) | z | arm-only / ref-only correct |", "|---|---|---|---|---|---|---|"]
for g in sorted(gaps, key=key):
    q = gaps[g]
    zs = "" if q["z"] is None else f"{q['z']:+.2f}"
    L.append(f"| {g} - {q['ref']} | {q['n']} | {q['gap']:+.3f} | {q['se']:.3f} | [{q['ci95'][0]:+.3f}, {q['ci95'][1]:+.3f}] | "
             f"{zs} | {q['arm_only_correct']} / {q['ref_only_correct']} |")
L += ["", "Decision rows: " + json.dumps(decision)]
open(os.path.join(a.res, "tables.md"), "w").write("\n".join(L) + "\n")

# examples: per 2B quantized cell at each think cap and nothink, one win and one loss vs bf16 sample (first by item order)
E = []
for g in sorted(gaps, key=key):
    q = gaps[g]; A, B = per_item[g], per_item[q["ref"]]
    for lab, cond in (("win", lambda i: A[i]["correct"] and not B[i]["correct"]),
                      ("loss", lambda i: B[i]["correct"] and not A[i]["correct"])):
        hit = [i for i in sorted(A) if cond(i)]
        if hit:
            i = hit[0]
            E.append(f"### {g} {lab} item {i} (gold {A[i]['gold']})\n- arm: {A[i]['ftype']}, ans {A[i]['answer']}, tokens "
                     f"{A[i]['n_tokens']}, </think> at {A[i]['think_end_pos']}, margin med {A[i]['margin_median']:.2f}, "
                     f"ent {A[i]['ent_mean']:.3f}, rep {A[i]['repeat_ratio']:.2f}\n  tail: {A[i]['text_tail'][-250:]!r}\n"
                     f"- ref: {B[i]['ftype']}, ans {B[i]['answer']}, tokens {B[i]['n_tokens']}, </think> at "
                     f"{B[i]['think_end_pos']}, margin med {B[i]['margin_median']:.2f}, ent {B[i]['ent_mean']:.3f}, "
                     f"rep {B[i]['repeat_ratio']:.2f}\n  tail: {B[i]['text_tail'][-250:]!r}\n")
open(os.path.join(a.res, "examples.md"), "w").write("\n".join(E))
print(json.dumps(decision, indent=1))
