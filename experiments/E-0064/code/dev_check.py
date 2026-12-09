"""E-0064 prereg code change (v): dev re-check before any verdict generation. 40 E-0063 dev items (GSM8K train), 4B,
rtn8 and ef8, registered sampler + token-level scorer (run_eval.py). Start condition: acc_ef8 - acc_rtn8 >= 0.10.
Writes results/dev_recheck/dev_check.json (pass flag read by launch.sh); paired bootstrap interval reported only."""
import json, sys
import numpy as np
import items as I

D = "/SSD/actquant_rloop/work/rloop/experiments/E-0064/results/dev_recheck"
want = I.ids_for("train")
r = {a: {x["idx"]: x for x in map(json.loads, open(f"{D}/4B_{a}.jsonl")) } for a in ("rtn8", "ef8")}
cover = all(sorted(v) == sorted(want) for v in r.values()) and len(want) == 40
acc = {a: np.array([float(r[a][i]["correct"]) for i in want]) for a in r}
d = acc["ef8"] - acc["rtn8"]
bi = np.random.default_rng(64001).integers(0, 40, (10000, 40))
res = {"n": 40, "ids_cover_dev40": cover, "acc": {a: float(v.mean()) for a, v in acc.items()},
       "correct": {a: int(v.sum()) for a, v in acc.items()},
       "cap_rate": {a: float(np.mean([r[a][i]["hit_cap"] for i in want])) for a in r},
       "ftypes": {a: {t: sum(x["ftype"] == t for x in r[a].values()) for t in {x["ftype"] for x in r[a].values()}} for a in r},
       "ef8_minus_rtn8": float(d.mean()), "ci95": [float(np.percentile(d[bi].mean(1), 2.5)), float(np.percentile(d[bi].mean(1), 97.5))],
       "only_ef8": int(((acc["ef8"] == 1) & (acc["rtn8"] == 0)).sum()), "only_rtn8": int(((acc["ef8"] == 0) & (acc["rtn8"] == 1)).sum()),
       "threshold": 0.10}
res["pass"] = bool(cover and res["ef8_minus_rtn8"] >= 0.10)
json.dump(res, open(f"{D}/dev_check.json", "w"), indent=1)
print(json.dumps(res, indent=1))
