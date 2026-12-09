"""Sanity (prereg 'Sanity'): E-0069's 64 dev documents reproduce its [256, 1024) post-release numbers within SE.
run70.py --model 2b --D 1024 on E-0069's results/docs.pt units (same batching, batch 32) -> compare the mean excess NLL of
pert / kvswap / recip over post-release steps [256, 1024) with E-0069's l0q4 / kvswap / recip (results/metrics.json):
pass if |diff| <= E-0069's SE for each; also reports bit-identity of the per-step NLL arrays with E-0069's raw.
Also checks the no-op splices (identical NLL) and fp-vs-fp (noop_fp - fp) = 0.
usage: python code/repro69.py <raw dir> <out json>"""
import json
import sys

import numpy as np

sys.path.insert(0, "/SSD/actquant_rloop/work/rloop/experiments/E-0069/code")
import analyze as A69  # noqa: E402
from aggregate import load  # noqa: E402

E69 = "/SSD/actquant_rloop/work/rloop/experiments/E-0069/results/"
raw, out = sys.argv[1:3]
D, run = load(raw)
M69 = json.load(open(E69 + "metrics.json"))["excess"]
R69 = A69.load(E69 + "raw")
assert list(D["docs"]) == list(R69["docs"])
res = {}
for mine, theirs in (("pert", "l0q4"), ("kvswap", "kvswap"), ("recip", "recip")):
    e = D[f"{mine}.nll"] - D["fp.nll"]
    v = float(np.nanmean(e[:, 1024 + 256:2048], 1).mean())
    ref = M69[f"{theirs}|post_256_1024"]["all"]
    res[mine] = dict(e70=v, e69=ref["mean"], se69=ref["se"], diff=v - ref["mean"], within_se=abs(v - ref["mean"]) <= ref["se"],
                     nll_bit_identical_to_e69=bool(np.array_equal(D[f"{mine}.nll"], R69[f"{theirs}.nll"], equal_nan=True)))
res["fp_bit_identical_to_e69"] = bool(np.array_equal(D["fp.nll"], R69["fp.nll"]))
for nm, ref in (("noop_fp", "fp"), ("noop_pert", "pert")):
    k = len(D[f"{nm}.nll"])
    x, y = D[f"{nm}.nll"][:, 1024:], D[f"{ref}.nll"][:k, 1024:]
    ok = np.isfinite(x)
    res[nm] = dict(docs=k, steps=int(ok[0].sum()), identical=bool(np.array_equal(x[ok], y[ok])),
                   max_abs_diff=float(np.abs(x[ok] - y[ok]).max()))
res["fp_vs_fp_max_abs"] = res["noop_fp"]["max_abs_diff"]
res["pass"] = bool(all(res[k]["within_se"] for k in ("pert", "kvswap", "recip")) and res["noop_fp"]["identical"]
                   and res["noop_pert"]["identical"])
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
