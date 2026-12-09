"""E-0063 items 1-2 (CPU only, no generation).
1. Eligible fresh GSM8K test items and the seeded verdict draw of 300 (ids only; NOT run).
2. E-0054 gap recomputed from its stored rows with capped (unfinished) outputs scored wrong, cap-hit rates per arm.
"""
import base64, glob, json, random, zlib, os
import numpy as np

ROOT = "/SSD/actquant_rloop/work/rloop"
E54 = f"{ROOT}/experiments/E-0054/results/gsm8k"
OUT = f"{ROOT}/experiments/E-0063/results"
SEED = 63063  # fixed draw seed for the C-0151 verdict pool

# ---- item 1
sub = json.load(open("/SSD/actquant_rloop/E-0054/hybridquant/results/gsm8k_subset200.json"))
e54 = set(sub["indices"][:200])
used_rows = set()
for f in glob.glob(f"{E54}/*.jsonl"):
    for l in open(f):
        if l.strip():
            used_rows.add(json.loads(l)["idx"])
other = {}
for f in glob.glob(f"{ROOT}/experiments/E-0061/results/**/rows_gsm8k.jsonl", recursive=True):
    s = set()
    for l in open(f):
        if l.strip():
            s.add(json.loads(l)["idx"])
    other[f.replace(ROOT + "/", "")] = s
N_TEST = 1319
elig = sorted(set(range(N_TEST)) - e54 - used_rows)
all_other = set().union(*other.values()) if other else set()
elig_strict = sorted(set(elig) - all_other)
rng = random.Random(SEED)
draw = sorted(rng.sample(elig_strict, 300))
item1 = {"gsm8k_test_total": N_TEST, "e0054_subset": len(e54), "e0054_rows_idx_outside_subset": len(used_rows - e54),
         "eligible_not_in_E0054": len(elig),
         "other_project_gsm8k_test_use": {k: len(v) for k, v in other.items()},
         "other_use_outside_E0054_subset": len(all_other - e54),
         "eligible_strict(not in E-0054 nor E-0061)": len(elig_strict),
         "draw_seed": SEED, "draw_n": 300, "draw_from": "eligible_strict", "draw_ids": draw}
json.dump(item1, open(f"{OUT}/verdict_draw.json", "w"), indent=1)

# ---- item 2
def text(r):
    return zlib.decompress(base64.b64decode(r["text_zlib_b64"])).decode()

rows = {}
for f in sorted(glob.glob(f"{E54}/*.jsonl")):
    arm = os.path.basename(f)[:-6]
    d = {}
    for l in open(f):
        if l.strip():
            r = json.loads(l); d[r["idx"]] = r
    rows[arm] = d

def boot(a, b, n=10000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    g = np.random.default_rng(seed)
    i = g.integers(0, len(a), (n, len(a)))
    d = (a[i] - b[i]).mean(1)
    return float((a - b).mean()), [float(np.quantile(d, .025)), float(np.quantile(d, .975))]

item2 = {"arms": {}, "gaps": {}}
for arm, d in rows.items():
    ids = sorted(d)
    c = [bool(d[i]["correct"]) for i in ids]
    cap = [bool(d[i]["hit_budget"]) for i in ids]
    cw = [x and not h for x, h in zip(c, cap)]
    ft = {"correct_finished": 0, "correct_but_capped": 0, "capped_wrong": 0, "finished_wrong": 0, "no_answer_finished": 0}
    think_closed_capped = 0
    for i in ids:
        r = d[i]
        if r["hit_budget"]:
            ft["correct_but_capped" if r["correct"] else "capped_wrong"] += 1
            think_closed_capped += "</think>" in text(r)
        elif r["correct"]:
            ft["correct_finished"] += 1
        elif r["answer"] is None:
            ft["no_answer_finished"] += 1
        else:
            ft["finished_wrong"] += 1
    ntok = [d[i]["n_tokens"] for i in ids]
    item2["arms"][arm] = {"n": len(ids), "acc_stored": float(np.mean(c)), "acc_capped_wrong": float(np.mean(cw)),
                          "cap_rate": float(np.mean(cap)), "failure_types": ft,
                          "capped_with_think_closed": think_closed_capped,
                          "tok_median": float(np.median(ntok)), "tok_mean": float(np.mean(ntok))}
for m in ("4b", "2b"):
    for a, b in (("fp", "s8"), ("s8ef", "s8"), ("fp", "s8ef")):
        A, B = rows.get(f"{m}_{a}"), rows.get(f"{m}_{b}")
        if not A or not B:
            continue
        ids = sorted(set(A) & set(B))
        for rule in ("stored", "capped_wrong"):
            f = (lambda r: bool(r["correct"])) if rule == "stored" else (lambda r: bool(r["correct"]) and not r["hit_budget"])
            est, ci = boot([f(A[i]) for i in ids], [f(B[i]) for i in ids])
            item2["gaps"][f"{m} {a}-{b} [{rule}]"] = {"n": len(ids), "diff": est, "ci95": ci}
json.dump(item2, open(f"{OUT}/e0054_gap.json", "w"), indent=1)
print(json.dumps({k: v for k, v in item1.items() if k != "draw_ids"}, indent=1))
print(json.dumps(item2, indent=1))
