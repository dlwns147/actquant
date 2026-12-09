"""Known-answer contrast for analyze.py: synthetic streams with planted excess.
fp: random NLL; l0q4 = fp + 0.10 after release (+0.05 before); kvswap = fp + 0.03 after release; recip = fp + 0.07
after release (all + per-doc noise, demeaned over docs). Expected: excess(l0q4, post) = 0.10, removed = 1 - 0.03/0.10 = 0.70,
carried = 0.07/0.10 = 0.70, removed - carried = 0. Writes results to argv[1]/known_answer.json."""
import json
import os
import sys

import numpy as np

import analyze as A

out = sys.argv[1]
raw = os.path.join(out, "ka_raw")
os.makedirs(raw, exist_ok=True)
r = np.random.default_rng(1)
n, S, TR = 64, A.S, A.TR
fp = r.gamma(2, 1, (n, S)).astype(np.float32)
def noise():
    z = r.normal(0, .02, (n, 1)); z -= z.mean()          # exactly mean 0 over docs
    return (z * np.ones((1, S))).astype(np.float32)
arr = {"fp.nll": fp}
post = np.zeros((n, S), np.float32); post[:, TR:] = 1
pre = 1 - post
arr["l0q4.nll"] = fp + .10 * post + .05 * pre + noise()
for a in ("l12q4", "l20q4", "l0q6"):
    arr[f"{a}.nll"] = fp.copy()
k = fp + .03 * post + noise(); k[:, :TR] = np.nan; arr["kvswap.nll"] = k
c = fp + .07 * post + noise(); c[:, :TR] = np.nan; arr["recip.nll"] = c
full = {}
for kk, v in arr.items():
    a = kk.split(".")[0]
    full[f"{a}.nll"] = v
    full[f"{a}.margin"] = np.ones((n, S), np.float16)
    full[f"{a}.argmax"] = np.zeros((n, S), np.int32)
full["gmean.0"] = np.full((n, 16), -np.log(2) / 8.0, np.float32)          # every head: half-life 8 tokens
docs = np.array([f"pg19-{i}" if i < 32 else f"freelaw-{i}" for i in range(n)])
np.savez_compressed(os.path.join(raw, "batch0.npz"), docs=docs, **full)
json.dump(dict(timing=[dict(batch=0, B=n, stream="fp", steps=S, sec=1.0)], gpu="none", max_mem_gb=0,
               docs=[dict(doc=d, source=d.split("-")[0]) for d in docs]), open(os.path.join(raw, "run.json"), "w"))
A.main(raw, os.path.join(out, "ka_out"))
M = json.load(open(os.path.join(out, "ka_out", "metrics.json")))
f = M["fractions"]["ge20_hmax"]["all"]
res = dict(expected=dict(hl=8.0, excess_ge20=0.10, excess_pre=0.05, removed=0.70, carried=0.70, diff=0.0),
           actual=dict(hl=M["half_lives_l0"]["max"], excess_ge20=M["excess"]["l0q4|ge20_hmax"]["all"]["mean"],
                       excess_pre=M["excess"]["l0q4|pre_all"]["all"]["mean"], removed=f["removed"]["value"],
                       carried=f["carried"]["value"], diff=f["sum_removed_minus_carried"]["value"]),
           windows=M["windows_hmax"], tolerance=0.01)
res["pass"] = all(abs(res["expected"][k] - res["actual"][k]) <= .01 for k in res["expected"])
json.dump(res, open(os.path.join(out, "known_answer.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
