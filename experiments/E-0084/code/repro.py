"""Repro check: E-0084 a2 nothink:greedy on E-0068's first batch (first 100 test items, bs 100) vs E-0068's stored ids."""
import json, sys
new = {json.loads(l)["idx"]: json.loads(l) for l in open(sys.argv[1])}
old = {}
for l in open("/SSD/actquant_rloop/work/rloop/experiments/E-0068/results/raw/gsm/a2_nothink_greedy.jsonl"):
    r = json.loads(l)
    if r["idx"] in new: old[r["idx"]] = r
same = [i for i in new if i in old and new[i]["ids"] == old[i]["ids"]]
corr = sum(new[i]["correct"] == old[i]["correct"] for i in new if i in old)
out = dict(n_new=len(new), n_old_matched=len(old), identical_ids=len(same), same_correct=corr,
           acc_new=sum(r["correct"] for r in new.values()) / len(new),
           acc_old=sum(r["correct"] for r in old.values()) / max(1, len(old)))
first = [i for i in new if i in old and new[i]["ids"] != old[i]["ids"]][:5]
out["first_diff_pos"] = {i: next((k for k, (x, y) in enumerate(zip(new[i]["ids"], old[i]["ids"])) if x != y), None) for i in first}
print(json.dumps(out)); json.dump(out, open(sys.argv[2], "w"))
