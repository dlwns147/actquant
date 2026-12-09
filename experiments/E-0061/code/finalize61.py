"""E-0061 finalize: rows -> per_unit.jsonl, metrics.json, tables.md, outputs.jsonl, bytes.json, sanity_full.json.

  python code/finalize61.py --rows results/full --dest results            (full run)
  python code/finalize61.py --rows results/smoke --dest results/smoke     (smoke)

per_unit metrics: acc_mkniah16k / acc_lookup8k / acc_gsm8k (0/1 per item), nll_wiki32k (mean NLL of a 32K window;
PPL = exp(mean NLL) in the tables). group = cell; by = task, w_bits, kv_bits, wq, state, decile, ftype.
Loss vs BF16 = cell - w16_kv16_bf16, paired by unit, bootstrap 95% interval (2000 resamples, seed 0).
Bytes: e61.cell_bytes (packing-formula estimates) at 1x32K, 8x32K, 64x4K. Pareto per regime and task: cells not
dominated in (total bytes excl. EF residual, loss). Equal-memory neighbours: cell pairs whose totals differ by <= 5 %.
"""
import argparse
import base64
import json
import math
import os
import random
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e61 import CELLS, REGIMES, byte_model, cell_bytes  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rows", required=True)
ap.add_argument("--dest", required=True)
ap.add_argument("--expect", type=int, default=0, help="1 = require the registered units per arm (full run)")
a = ap.parse_args()
REF = "w16_kv16_bf16"
TASKS = {"mkniah16k": ("acc_mkniah16k", "pid", 100), "lookup8k": ("acc_lookup8k", "pid", 100),
         "gsm8k": ("acc_gsm8k", "idx", 200), "ppl": ("nll_wiki32k", "window", 8)}


def load(task):
    p = os.path.join(a.rows, f"rows_{task}.jsonl")
    if not os.path.exists(p):
        return []
    seen, out = set(), []
    for x in open(p):
        r = json.loads(x)
        k = (r[TASKS[task][1]], r["cell"])
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


rows = {t: load(t) for t in TASKS}
per_unit, outputs = [], []
for t, R in rows.items():
    metric, uk, _ = TASKS[t]
    for r in R:
        c = CELLS[r["cell"]]
        by = dict(task=t, w_bits=c["w"], kv_bits=c["kv"], wq=c["wq"] or "bf16", state=c["state"],
                  decile=r.get("decile", "na"), ftype=r.get("ftype", "na"))
        val = r["nll"] if t == "ppl" else r["correct"]
        per_unit.append(dict(metric=metric, group=r["cell"], unit=str(r[uk]), value=val, by=by))
        o = {k: r.get(k) for k in ("task", "cell", "answer", "gold", "ftype", "subtype", "n_gen", "n_tokens", "stop",
                                   "margin", "gold_first_lp", "p_gold_first", "top5_ids", "top5_lp", "fa_pos", "fa_lp",
                                   "fa_token", "fa_top5_lp", "hit_budget", "repeat_ratio", "sec", "nll", "ppl",
                                   "nll_per_chunk", "state_relerr_snap", "state_relerr_prefill", "decile", "depth")
             if k in r}
        o["unit"] = str(r[uk])
        if "text_zlib_b64" in r:
            txt = zlib.decompress(base64.b64decode(r["text_zlib_b64"])).decode()
            o["text_head"], o["text_tail"] = txt[:300], txt[-300:]
            o["text_file"] = os.path.join(a.rows, "rows_gsm8k.jsonl")
        outputs.append(o)
os.makedirs(a.dest, exist_ok=True)
with open(os.path.join(a.dest, "per_unit.jsonl"), "w") as f:
    for r in per_unit:
        f.write(json.dumps(r) + "\n")
with open(os.path.join(a.dest, "outputs.jsonl"), "w") as f:
    for r in outputs:
        f.write(json.dumps(r) + "\n")

rng = random.Random(0)


def boot_diff(xa, xb, n=2000):
    """paired mean difference a - b and its bootstrap 95% interval."""
    ks = sorted(set(xa) & set(xb))
    if not ks:
        return None, None, 0
    d = [xa[k] - xb[k] for k in ks]
    m = sum(d) / len(d)
    bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return m, [bs[int(0.025 * n)], bs[int(0.975 * n) - 1]], len(ks)


metrics = {"cells": {}, "ref": REF}
units = {}
for r in per_unit:
    units.setdefault((r["by"]["task"], r["group"]), {})[r["unit"]] = r["value"]
for (t, c), U in sorted(units.items()):
    vals = list(U.values())
    m = sum(vals) / len(vals)
    e = dict(n=len(vals), mean=m)
    if t == "ppl":
        e["ppl"] = math.exp(m)
    ref = units.get((t, REF))
    if ref and c != REF:
        d, ci, n = boot_diff(U, ref)
        e.update(diff_vs_ref=d, diff_ci95=ci, n_paired=n)
        if t == "ppl":
            e["ppl_ratio_vs_ref"] = math.exp(m) / math.exp(sum(ref.values()) / len(ref))
    R = [r for r in rows[t] if r["cell"] == c]
    ft = {}
    for r in R:
        ft[r.get("ftype", "na")] = ft.get(r.get("ftype", "na"), 0) + 1
    e["ftypes"] = ft
    if t in ("mkniah16k", "lookup8k"):
        e["cap"] = sum(r["cap"] for r in R)
        e["margin_mean"] = sum(r["margin"] for r in R) / len(R)
        e["margin_correct_rate_pos"] = sum(r["margin"] > 0 for r in R) / len(R)
        dec = {}
        for r in R:
            dec.setdefault(r["decile"], []).append(r["correct"])
        e["by_decile"] = {str(k): [sum(v) / len(v), len(v)] for k, v in sorted(dec.items())}
    if t == "gsm8k":
        e["mean_tokens"] = sum(r["n_tokens"] for r in R) / len(R)
        e["hit_budget"] = sum(r["hit_budget"] for r in R)
        e["boxed"] = sum(r["boxed"] for r in R)
        e["repeat_ratio_mean"] = sum(r["repeat_ratio"] for r in R) / len(R)
        mg = [r["margin"] for r in R if r["margin"] is not None]
        e["fa_margin_mean"] = sum(mg) / len(mg) if mg else None
        e["fa_margin_n"] = len(mg)
    e["sec_per_item"] = sum(r["sec"] for r in R) / len(R)
    metrics["cells"].setdefault(t, {})[c] = e

# bytes (shapes only: meta device)
import torch  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

cfg = AutoConfig.from_pretrained("/SSD/huggingface/Qwen/Qwen3.5-2B")
with torch.device("meta"):
    mm = AutoModelForCausalLM.from_config(cfg)
bm = byte_model(mm)
bytes_ = {c: {rg: cell_bytes(bm, CELLS[c], *bs) for rg, bs in REGIMES.items()} for c in CELLS}
json.dump(dict(model_shapes=dict(n_lin=bm["n_lin"], n_other=bm["n_other"], n_att=bm["n_att"], n_rec=bm["n_rec"]),
               regimes=REGIMES, cells=bytes_), open(os.path.join(a.dest, "bytes.json"), "w"), indent=1)

# pareto + neighbours
pareto = {}
for rg in REGIMES:
    tot = {c: bytes_[c][rg]["total_excl_ef"] for c in CELLS}
    nb = []
    cl = sorted(CELLS, key=lambda c: tot[c])
    for i, x in enumerate(cl):
        for y in cl[i + 1:]:
            if abs(tot[y] - tot[x]) / tot[x] <= 0.05:
                nb.append([x, y, round(tot[y] / tot[x] - 1, 4)])
    pareto[rg] = {"neighbours_5pct": nb, "front": {}}
    for t in metrics["cells"]:
        E = metrics["cells"][t]
        loss = {c: (E[c]["mean"] - E[REF]["mean"]) * (1 if t == "ppl" else -1) for c in E if REF in E}
        front = [c for c in loss if not any((tot[d] <= tot[c] and loss[d] <= loss[c]) and
                                            (tot[d] < tot[c] or loss[d] < loss[c]) for d in loss)]
        pareto[rg]["front"][t] = sorted(front, key=lambda c: tot[c])
metrics["pareto"] = pareto

# sanity read-outs that need full cells
san = {}
if "ppl" in metrics["cells"] and REF in metrics["cells"]["ppl"]:
    p = metrics["cells"]["ppl"][REF]
    san["bf16_ppl_chunked_vs_E0054_single_pass"] = dict(value=p["ppl"], E0054=9.5487, n_windows=p["n"],
                                                        rel_diff=p["ppl"] / 9.5487 - 1)
if "gsm8k" in metrics["cells"] and "w16_kv16_s8ef" in metrics["cells"]["gsm8k"]:
    g = metrics["cells"]["gsm8k"]["w16_kv16_s8ef"]
    k, n = 58, 200  # E-0054 2B S8EF: 0.290
    z = 1.96
    ph = k / n
    cen = (ph + z * z / (2 * n)) / (1 + z * z / n)
    hw = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    san["gsm8k_s8ef_vs_E0054"] = dict(value=g["mean"], n=g["n"], E0054=0.29, wilson95_E0054=[cen - hw, cen + hw],
                                      inside=(cen - hw) <= g["mean"] <= (cen + hw))
metrics["sanity_full"] = san
metrics["incomplete"] = {f"{t}:{c}": e["n"] for t, E in metrics["cells"].items() for c, e in E.items()
                         if e["n"] < TASKS[t][2]}
json.dump(metrics, open(os.path.join(a.dest, "metrics.json"), "w"), indent=1)

# tables.md
L = ["# E-0061 tables (generated by code/finalize61.py)", ""]
order = list(CELLS)
L.append("## Accuracy / PPL per task x cell (loss = cell - BF16 ref, paired bootstrap 95% CI)")
L.append("| cell | " + " | ".join(t for t in TASKS if t in metrics["cells"]) + " |")
L.append("|---|" + "---|" * len([t for t in TASKS if t in metrics["cells"]]))
for c in order:
    cols = []
    for t in TASKS:
        if t not in metrics["cells"]:
            continue
        e = metrics["cells"][t].get(c)
        if not e:
            cols.append("-")
            continue
        v = f"{e['ppl']:.3f}" if t == "ppl" else f"{e['mean']:.3f}"
        if "diff_vs_ref" in e and e["diff_vs_ref"] is not None:
            ci = e["diff_ci95"]
            v += f" ({e['diff_vs_ref']:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}])"
        cols.append(v + f" n{e['n']}")
    L.append(f"| {c} | " + " | ".join(cols) + " |")
L += ["", "(ppl column: PPL; the loss is in mean NLL per token)", "", "## Failure types per task x cell"]
for t in TASKS:
    if t not in metrics["cells"]:
        continue
    L.append(f"- {t}: " + "; ".join(f"{c} {metrics['cells'][t][c]['ftypes']}" for c in order
                                    if c in metrics["cells"][t] and t != "ppl"))
L += ["", "## Needle depth decile (accuracy, n) for MK-NIAH / lookup"]
for t in ("mkniah16k", "lookup8k"):
    if t in metrics["cells"]:
        for c in order:
            if c in metrics["cells"][t]:
                L.append(f"- {t} {c}: " + " ".join(f"d{k}:{v[0]:.2f}/{v[1]}" for k, v in
                                                     metrics["cells"][t][c]["by_decile"].items()))
L += ["", "## Bytes per regime (packing-formula estimates, GB = 1e9 B; total excludes the EF residual buffer)"]
L.append("| cell | " + " | ".join(f"{rg} W / KV / state / total (+EF)" for rg in REGIMES) + " |")
L.append("|---|" + "---|" * len(REGIMES))
for c in order:
    L.append(f"| {c} | " + " | ".join(
        f"{(b['w_linear'] + b['w_other']) / 1e9:.3f} / {b['kv'] / 1e9:.3f} / {(b['state'] + b['conv']) / 1e9:.3f} / "
        f"{b['total_excl_ef'] / 1e9:.3f} (+{b['state_ef_residual'] / 1e9:.3f})" for b in bytes_[c].values()) + " |")
L += ["", "## Pareto fronts (bytes excl. EF residual vs loss) and equal-memory neighbours (<= 5 %)"]
for rg, P in pareto.items():
    L.append(f"- {rg}: " + "; ".join(f"{t}: {' < '.join(v)}" for t, v in P["front"].items()))
    L.append(f"  - neighbours: {P['neighbours_5pct']}")
L += ["", "## Sanity read-outs from full cells", "```", json.dumps(san, indent=1), "```"]
if metrics["incomplete"]:
    L += ["", f"Incomplete cells (n below registered): {metrics['incomplete']}"]
open(os.path.join(a.dest, "tables.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L[:40]))
if a.expect and metrics["incomplete"]:
    print("INCOMPLETE", metrics["incomplete"])
    sys.exit(3)
