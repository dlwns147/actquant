"""E-0004: build results/metrics.json and figures from a results run directory (endpoints.json).
Usage: python e0004_figures.py <results_dir> <run_subdir>
"""
import json, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res = sys.argv[1]
run = os.path.join(res, sys.argv[2])
E = json.load(open(os.path.join(run, "endpoints.json")))
B = ["4.548", "5.155", "5.357", "5.762"]
D = ["row", "row_control", "query", "query_sepframe", "document"]

metrics = {}
for b in ["5.155", "5.762"]:
    metrics[f"query_lower_endpoint_{b}"] = {
        d: [E[f"{d}|{b}"]["seeds"][s]["lo"] for s in ("17", "31", "53")] for d in D}
json.dump(metrics, open(os.path.join(res, "metrics.json"), "w"), indent=1)

os.makedirs(os.path.join(res, "figures"), exist_ok=True)
fig, ax = plt.subplots(figsize=(7.5, 4))
cols = {"row": "#888888", "row_control": "#4c72b0", "query": "#c44e52", "query_sepframe": "#dd8452", "document": "#55a868"}
for i, b in enumerate(B):
    for j, d in enumerate(D):
        e = E[f"{d}|{b}"]
        y = i + (j - 2) * 0.14
        ax.plot([e["lo"], e["hi"]], [y, y], color=cols[d], lw=2.5, label=d if i == 0 else None)
        ax.plot(e["point"], y, "k|", ms=6)
ax.axvline(0, color="k", lw=0.8, ls="--")
ax.set_yticks(range(len(B)))
ax.set_yticklabels([f"{b} GiB" for b in B])
ax.set_xlabel("knapsack − s0le, 8-family macro (score points); 95% percentile interval")
ax.set_title("E-0004: interval by resampling unit (30,000 pooled replicates)")
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(res, "figures", "intervals_by_design.png"), dpi=110)

yaml = """- file: figures/intervals_by_design.png
  title: Knapsack minus s0le macro interval under five resampling units
  caption: Lines are pooled 95% percentile intervals (3 seeds x 10,000 replicates); tick = unchanged point estimate. row = archive-style per-task rows; row_control = rows stratified by task and question-membership group; query = all rows of an underlying question drawn together (primary); query_sepframe = query with HELMET and LongBench frames kept separate; document = LongBench document tasks clustered by source context.
  how_to_read: Compare each colored line's left end with the dashed zero line at 5.155 and 5.762 GiB.
  claim: C-0031
"""
open(os.path.join(res, "figures.yaml"), "w").write(yaml)
print("ok")
