"""E-0059 step 3b: build the spike / fisher / rand arms at equal bytes on base --base -> results/arms_b<base>.json.

spike : base + 8-bit restore of every row of the spike-writing tensors (results/step1/spike_writers.json: per
        pre-attention GDN layer j-1, the tensor among out_proj / down_proj whose ablation removes the larger share of
        the top-4 |h| at the input of full-attention layer j, BF16, 32 prompts).
fisher: base + 8-bit restore of the rows with the largest empirical Fisher (results/fisher_b<base>/fisher_rows.pt, all
        decoder linears), taken in descending order while they fit in the spike arm's extra bytes; the remainder (< one
        row) is filled by the first groups of the next row, so the bytes differ by less than one group.
rand  : base + 8-bit restore of the same tensor type in a random non-pre-attention GDN layer of the same 4-layer block
        (layer 4b or 4b+1 for writer layer 4b+2; one draw, seed 59301): same shapes, so bytes are equal.
Also records the Jaccard overlap of the fisher rows with the spike-writer rows (row = (tensor, output row)), and the
Fisher-mass share of the spike rows.
"""
import argparse
import hashlib
import json
import os
import random

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--base", type=int, default=3)
ap.add_argument("--fisher", required=True)
ap.add_argument("--writers", default="results/step1/spike_writers.json")
ap.add_argument("--out", required=True)
a = ap.parse_args()
W_GROUP = 128
F = torch.load(a.fisher)
# shapes: out rows from F; in cols from the model config (decoder linears of Qwen3.5-2B)
from safetensors import safe_open  # noqa: E402
import glob  # noqa: E402

cols = {}
for f in glob.glob("/SSD/huggingface/Qwen/Qwen3.5-2B/*.safetensors"):
    with safe_open(f, "pt") as s:
        for k in s.keys():
            if ".layers." in k and k.endswith(".weight") and "mtp" not in k and "visual" not in k:
                name = k.split(".layers.", 1)[1][:-len(".weight")]
                if name in F:
                    cols[name] = s.get_slice(k).get_shape()[1]
assert set(cols) == set(F), (len(cols), len(F), sorted(set(F) - set(cols))[:5])
b = a.base


def rowcost(n):
    return cols[n] * (8 - b) / 8  # extra bytes of one row restored from b to 8 bits (scales / zeros: same count)


def gcost():
    return W_GROUP * (8 - b) / 8


writers = json.load(open(a.writers))["writers"]
spike_rows = {(n, r) for n in writers for r in range(F[n].numel())}
budget = sum(rowcost(n) * F[n].numel() for n in writers)
# fisher
allrows = sorted(((float(F[n][r]), n, r) for n in F for r in range(F[n].numel())), reverse=True)
sel, spent, partial = [], 0.0, None
for v, n, r in allrows:
    c = rowcost(n)
    if spent + c <= budget:
        sel.append((n, r))
        spent += c
    else:
        ng = int((budget - spent) // gcost())
        if ng > 0:
            partial = (n, r, ng)
            spent += ng * gcost()
        break
fisher_rows = set(sel) | ({(partial[0], partial[1])} if partial else set())
jac = len(fisher_rows & spike_rows) / len(fisher_rows | spike_rows)
totF = sum(float(v.sum()) for v in F.values())
spikeF = sum(float(F[n].sum()) for n in writers)
fisherF = sum(float(F[n][r]) for n, r in sel)
# rand
rng = random.Random(59301)
rand_t = []
for n in writers:
    lay, rest = n.split(".", 1)
    lay = int(lay)
    blk = lay // 4
    choice = rng.choice([4 * blk, 4 * blk + 1])
    rand_t.append(f"{choice}.{rest}")
rand_bytes = sum(rowcost(n) * F[n].numel() for n in rand_t)


def full(names):
    return {n: {"rows": list(range(F[n].numel())), "partial": None} for n in names}


fr = {}
for n, r in sel:
    fr.setdefault(n, {"rows": [], "partial": None})["rows"].append(r)
if partial:
    fr.setdefault(partial[0], {"rows": [], "partial": None})["partial"] = [partial[1], partial[2]]
per_tensor = {}
for n, r in fisher_rows:
    per_tensor[n] = per_tensor.get(n, 0) + 1
by_kind = {}
for n, k in per_tensor.items():
    kind = n.split(".", 1)[1]
    by_kind[kind] = by_kind.get(kind, 0) + k
arms = {
    "spike": dict(spec={"base": b, "restore": full(writers)}, extra_bytes=budget, tensors=writers),
    "fisher": dict(spec={"base": b, "restore": fr}, extra_bytes=spent, n_rows=len(sel),
                   partial=list(partial) if partial else None),
    "rand": dict(spec={"base": b, "restore": full(rand_t)}, extra_bytes=rand_bytes, tensors=rand_t),
}
res = dict(base=b, fisher_file=a.fisher, fisher_sha=hashlib.sha256(open(a.fisher, "rb").read()).hexdigest()[:16],
           writers=writers, budget_bytes=budget, group_bytes=gcost(),
           bytes_diff_fisher_minus_spike=spent - budget, bytes_diff_rand_minus_spike=rand_bytes - budget,
           equal_within_one_group=abs(spent - budget) < gcost() and abs(rand_bytes - budget) < gcost(),
           jaccard_fisher_vs_spike_rows=jac, n_spike_rows=len(spike_rows), n_fisher_rows=len(fisher_rows),
           n_overlap=len(fisher_rows & spike_rows), fisher_mass_share_spike_tensors=spikeF / totF,
           fisher_mass_share_fisher_rows=fisherF / totF,
           fisher_rows_per_tensor_top=sorted(per_tensor.items(), key=lambda x: -x[1])[:25],
           fisher_rows_by_kind=by_kind, arms=arms)
json.dump(res, open(a.out, "w"))
print(json.dumps({k: v for k, v in res.items() if k != "arms"}, indent=1))
