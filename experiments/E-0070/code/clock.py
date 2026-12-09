"""E-0070 clock: layer-0 effective median half-life h per model (E-0069 method) -> results/clock.json.

Input: results/clock_raw/<model>/batch*.npz from run70.py --mode clock (FP stream over 2048 decode steps of 32 E-0069
development documents: its first 16 pg19 + first 16 freelaw units; never verdict documents).
Per doc and layer-0 head: first step t with ||E_t|| <= ||E_0|| / 2 (inf if never within the steps); per head the median
over docs; h = the median over heads (E-0069 'emed'). Decode horizon D = max(5376, ceil(40 h + 256)).
Registered windows (post-release steps, relative to T_r): [round(k1 h), round(k2 h)) for (k1, k2) in
(20, 40) primary, (2, 5), (5, 10), (10, 20) secondary.
usage: python code/clock.py <clock_raw dir> <out json>
"""
import glob
import json
import math
import os
import sys

import numpy as np

WINDOWS = {"W20_40": (20, 40), "W2_5": (2, 5), "W5_10": (5, 10), "W10_20": (10, 20)}


def h_of(raw):
    fs = sorted(glob.glob(os.path.join(raw, "batch*.npz")))
    e = np.concatenate([np.load(f)["enorm.0"] for f in fs], 1)             # [S, n, H]
    docs = np.concatenate([np.load(f)["docs"] for f in fs])
    below = e <= 0.5 * e[:1]
    first = np.where(below.any(0), below.argmax(0), np.inf)               # [n, H]
    per_head = np.median(first, 0)
    return float(np.median(per_head)), per_head, first, list(docs), e.shape[0]


def main(raw_root, out):
    res = {}
    for m in sorted(os.listdir(raw_root)):
        h, ph, first, docs, S = h_of(os.path.join(raw_root, m))
        D = max(5376, int(math.ceil(40 * h + 256)))
        res[m] = dict(h=h, D=D, S_total=1024 + D, n_docs=len(docs), docs=docs, clock_steps=S,
                      per_head_median=[float(x) for x in ph], n_censored_heads=int(np.isinf(ph).sum()),
                      per_doc_head_censored_frac=float(np.isinf(first).mean()),
                      windows={k: [int(round(a * h)), int(round(b * h))] for k, (a, b) in WINDOWS.items()})
    res["D_max"] = max(v["D"] for v in res.values() if isinstance(v, dict))
    res["min_tokens_eligible"] = 4096 + 1024 + res["D_max"]
    res["note"] = ("eligibility uses the larger D of the two models so that one frozen panel serves both; the registered "
                   "4096 + 1024 + D tokens (launch_2 issue 1: the final decode step has no target, no +1)")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ("h", "D", "windows", "n_censored_heads")})
                      for k, v in res.items() if k != "note"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
