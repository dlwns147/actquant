"""E-0074 MATH TRAIN dev items (EleutherAI/hendrycks_math, 7 subjects, train split = 7,500 items; disjoint from the
MATH test split that MATH-500 is drawn from). Global index = subject order below, then row order. 100 dev ids drawn once
with numpy default_rng(74000) (results/dev_ids.json). gold = the last \\boxed{} of the reference solution."""
import json, os
import numpy as np
import mathscore as M

SUBJ = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra",
        "precalculus"]
DEV = "/SSD/actquant_rloop/work/rloop/experiments/E-0074/results/dev_ids.json"


def all_rows():
    from datasets import load_dataset
    rows = []
    for s in SUBJ:
        for r in load_dataset("EleutherAI/hendrycks_math", s, split="train"):
            rows.append({"subject": s, "level": r["level"], "problem": r["problem"], "gold": M.last_boxed(r["solution"])})
    return rows


def dev_ids(n=100):
    if not os.path.exists(DEV):
        rows = all_rows()
        ids = [int(i) for i in np.random.default_rng(74000).permutation(len(rows)) if rows[int(i)]["gold"] is not None][:n]
        json.dump({"ids": ids, "rule": "MATH train (7 subjects concatenated), numpy default_rng(74000) permutation, "
                   "first 100 with a boxed gold"}, open(DEV, "w"))
    return json.load(open(DEV))["ids"]


def load(ids):
    rows = all_rows()
    return [(i, rows[i]["problem"], rows[i]["gold"], rows[i]["subject"], rows[i]["level"]) for i in ids]
