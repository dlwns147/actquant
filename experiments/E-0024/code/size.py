"""E-0024: size a future locked comparison at caps 5.155 / 5.762 GiB from E-0023 paired variances (CPU only)."""
import json, math, os, sys
from statistics import NormalDist

SRC = "/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/analysis/summary.json"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
OUT = os.path.abspath(OUT)
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
CAPS = ["5.155", "5.762"]
TASKS = ["json_kv", "kilt_nq", "kilt_triviaqa", "kilt_hotpotqa", "icl_banking77", "icl_clinic150"]
N_CONTRASTS, ALPHA_FW, MISS = 4, 0.05, 0.05
LEAD_PP = 2.0
Z = NormalDist().inv_cdf
zA = Z(1 - ALPHA_FW / N_CONTRASTS)   # z_0.9875
zB = Z(1 - MISS)                     # z_0.95
SE_TARGET = LEAD_PP / (zA + zB)

def se(vars_pp2, n):
    return math.sqrt(sum(vars_pp2) / (len(vars_pp2) ** 2 * n))

def min_n(vars_pp2):
    # smallest integer n with LEAD/SE(n) >= zA+zB  <=>  n >= sum(v)/(T^2 * SE_TARGET^2)
    exact = sum(vars_pp2) / (len(vars_pp2) ** 2 * SE_TARGET ** 2)
    n = max(1, math.ceil(exact - 1e-12))
    while LEAD_PP / se(vars_pp2, n) < zA + zB:
        n += 1
    while n > 1 and LEAD_PP / se(vars_pp2, n - 1) >= zA + zB:
        n -= 1
    return n, exact

# ---- known-answer checks
ka = {}
ka["six_tasks_sd24_n96_se1"] = abs(se([24.0 ** 2] * 6, 96) - 1.0) < 1e-12
v = [24.0 ** 2] * 6
_, e1 = min_n(v); _, e2 = min_n([2 * x for x in v])
ka["double_var_doubles_exact_n"] = abs(e2 / e1 - 2.0) < 1e-12
def validate(rows):
    keys = [(r["budget"], r["task"]) for r in rows]
    if len(keys) != len(set(keys)): return "duplicate task-cap entry"
    for c in CAPS:
        for t in TASKS:
            if (c, t) not in keys: return f"missing {c}/{t}"
    return "ok"
ka["rejects_duplicate"] = validate([{"budget": c, "task": t} for c in CAPS for t in TASKS] + [{"budget": "5.155", "task": "json_kv"}]) != "ok"
ka["rejects_missing"] = validate([{"budget": c, "task": t} for c in CAPS for t in TASKS][1:]) != "ok"
ka["passed"] = all(ka.values())
if not ka["passed"]:
    json.dump({"known_answer": ka}, open(os.path.join(OUT, "sizing.json"), "w"), indent=2); sys.exit("known-answer failed")

# ---- read and validate the audited summary
d = json.load(open(SRC))
rows = d["tasks"]
val = {"task_cap_entries": validate(rows), "n_rows": len(rows)}
val["all_n_pairs_100"] = all(r["n_pairs"] == 100 for r in rows)
val["all_sd_finite_nonneg"] = all(isinstance(r["paired_sd"], (int, float)) and math.isfinite(r["paired_sd"]) and r["paired_sd"] >= 0 for r in rows)
val["bootstrap_scheme"] = d["bootstrap"]["scheme"]
val["no_shared_questions_across_tasks"] = "0 shared queries across tasks" in d["bootstrap"]["scheme"]
tpv = d["covariance"]["task_paired_var"]
val["sd2_matches_task_paired_var"] = all(abs(r["paired_sd"] ** 2 - tpv[r["budget"]][r["task"]]) < 1e-9 for r in rows if r["budget"] in tpv)
val["rejected_pairs"] = d["rejected_pairs"]
val["known_answer_E0023_passed"] = d["known_answer"]["passed"]
val["passed"] = (val["task_cap_entries"] == "ok" and val["n_rows"] == 12 and val["all_n_pairs_100"] and val["all_sd_finite_nonneg"]
                 and val["no_shared_questions_across_tasks"] and val["sd2_matches_task_paired_var"])
if not val["passed"]:
    json.dump({"known_answer": ka, "validation": val, "outcome": "inconclusive: invalid summary"}, open(os.path.join(OUT, "sizing.json"), "w"), indent=2)
    sys.exit("validation failed")

table = {c: {} for c in CAPS}
for r in rows:
    table[r["budget"]][r["task"]] = {"paired_sd_score": r["paired_sd"], "paired_sd_pp": 100 * r["paired_sd"],
                                    "paired_var_pp2": (100 * r["paired_sd"]) ** 2, "n_pairs": r["n_pairs"], "diff_pp": r["diff_pp"]}
res = {}
for c in CAPS:
    vv = [table[c][t]["paired_var_pp2"] for t in TASKS]
    out = {"sum_var_pp2": sum(vv), "se_macro_pp_at_n100_measured": se(vv, 100),
           "se_macro_pp_at_n100_double": se([2 * x for x in vv], 100)}
    for name, mult in (("measured", 1), ("double", 2)):
        n, exact = min_n([mult * x for x in vv])
        out[f"required_n_{name}"] = n; out[f"exact_n_{name}"] = exact
        out[f"se_at_required_n_{name}_pp"] = se([mult * x for x in vv], n)
    res[c] = out
summary = {
    "source": SRC, "known_answer": ka, "validation": val,
    "design": {"contrasts": N_CONTRASTS, "familywise_alpha_one_sided": ALPHA_FW, "miss_per_contrast": MISS,
               "z_alpha": zA, "z_beta": zB, "lead_pp": LEAD_PP, "se_target_pp": SE_TARGET,
               "formula": "SE_b(n)=sqrt(sum_t s_bt^2/(36 n)); smallest integer n with 2/SE_b(n) >= z_0.9875+z_0.95",
               "variance_reference": "E-0023 grid344-vs-knap7 (5.155) and grid-vs-knap13 (5.762) paired differences; applied to all four future contrasts"},
    "per_task_table": table, "per_cap": res,
    "largest_required_n_measured": max(res[c]["required_n_measured"] for c in CAPS),
    "largest_required_n_double": max(res[c]["required_n_double"] for c in CAPS),
    "unestimated_caps": d.get("unscored_here"),
}
json.dump(summary, open(os.path.join(OUT, "sizing.json"), "w"), indent=2)

# csv input table
with open(os.path.join(OUT, "per_task_sd.csv"), "w") as f:
    f.write("cap_gib,task,n_pairs,paired_sd_score,paired_sd_pp,paired_var_pp2,diff_pp\n")
    for c in CAPS:
        for t in TASKS:
            x = table[c][t]
            f.write(f"{c},{t},{x['n_pairs']},{x['paired_sd_score']:.6f},{x['paired_sd_pp']:.4f},{x['paired_var_pp2']:.4f},{x['diff_pp']:.4f}\n")

# metrics.json / per_unit.jsonl (single deterministic calculation; one value per group)
metrics = {"required_clusters_per_task": {f"{s}_{c}": [res[c][f"required_n_{s}"]] for s in ("measured", "double") for c in CAPS},
           "macro_se_pp_at_100": {f"{s}_{c}": [res[c][f"se_macro_pp_at_n100_{s}"]] for s in ("measured", "double") for c in CAPS},
           "paired_sd_pp": {c: [table[c][t]["paired_sd_pp"] for t in TASKS] for c in CAPS}}
json.dump(metrics, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
with open(os.path.join(OUT, "per_unit.jsonl"), "w") as f:
    for c in CAPS:
        for t in TASKS:
            f.write(json.dumps({"metric": "paired_sd_pp", "group": c, "unit": t, "value": table[c][t]["paired_sd_pp"]}) + "\n")
        for s in ("measured", "double"):
            f.write(json.dumps({"metric": "required_clusters_per_task", "group": f"{s}_{c}", "unit": f"cap-{c}", "value": res[c][f"required_n_{s}"]}) + "\n")
print(json.dumps({"known_answer": ka["passed"], "validation": val["passed"],
                  "per_cap": {c: {k: round(v, 4) if isinstance(v, float) else v for k, v in res[c].items()} for c in CAPS}}, indent=1))

# figure
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    w = 0.38
    for i, c in enumerate(CAPS):
        ax[0].bar([j + (i - 0.5) * w for j in range(6)], [table[c][t]["paired_sd_pp"] for t in TASKS], w, label=f"cap {c} GiB")
    ax[0].set_xticks(range(6)); ax[0].set_xticklabels(TASKS, rotation=30, ha="right", fontsize=8)
    ax[0].set_ylabel("paired SD of score difference (pp)"); ax[0].set_title("E-0023 per-task paired SD (100 pairs each)"); ax[0].legend(fontsize=8)
    for i, s in enumerate(("measured", "double")):
        vals = [res[c][f"required_n_{s}"] for c in CAPS]
        b = ax[1].bar([j + (i - 0.5) * w for j in range(2)], vals, w, label=f"{s} variance")
        ax[1].bar_label(b, fontsize=8)
    ax[1].axhline(100, color="gray", ls="--", lw=1, label="E-0023 size (100/task)")
    ax[1].set_xticks(range(2)); ax[1].set_xticklabels([f"{c} GiB" for c in CAPS])
    ax[1].set_ylabel("required clusters per task"); ax[1].set_title("Clusters for 2-pp lead, 4 contrasts"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "figures", "sizing.png"), dpi=100)
except Exception as e:
    print("figure failed:", e)
