"""E-0059 sanity tests (results/<out>/sanity.json):
 (b) base3 with a BF16 restore of ALL decoder linears reproduces the BF16 logits: max |d| <= 1e-3 over the vocab at
     the question's last token, on 4 prompts (2 MK-NIAH 16K + 2 lookup 8K; full prefill + question, as run59);
 (c) byte accounting: WeightArms.bytes of spike / fisher / rand (arms file) agree with each other within one group
     (80 bytes at base3) and with arms59's extra_bytes;
 plus the RTN quantizer's measured relative weight error per bit width (context for the arms).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

from common59 import (HybridQ, WeightArms, full_restore, load_model, log, make_lk, make_mk, prefill,  # noqa: E402
                      wiki_paragraphs)

ap = argparse.ArgumentParser()
ap.add_argument("--arms-file", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
model, tok, impl = load_model()
wa = WeightArms(model, bits=(8, 3))
paras = wiki_paragraphs("train")
P = make_mk(tok, paras, n=2) + make_lk(tok, paras, n=2)
res = {}


@torch.no_grad()
def qlogits(spec, pr):
    wa.set(spec)
    cache, _ = prefill(model, pr["ctx_ids"])
    s = HybridQ(model, {})
    lg = None
    for t in pr["q_ids"]:
        lg = s.step(torch.tensor([[t]], device="cuda:0"), cache)
    return lg[0]


d = []
for pr in P:
    l16 = qlogits({"base": 16}, pr)
    lr = qlogits({"base": 3, "restore": full_restore(wa, list(wa.mods)), "restore_bits": 16}, pr)
    l3 = qlogits({"base": 3}, pr)
    d.append(dict(pid=pr["pid"], max_abs_d_restoreall=float((lr - l16).abs().max()),
                  max_abs_d_base3=float((l3 - l16).abs().max())))
    log(d[-1])
res["restore_all"] = dict(rows=d, max=max(x["max_abs_d_restoreall"] for x in d), tol=1e-3,
                          pass_=max(x["max_abs_d_restoreall"] for x in d) <= 1e-3)
A = json.load(open(a.arms_file))
base_bytes = wa.bytes({"base": A["base"]})
by = {k: wa.bytes(v["spec"]) - base_bytes for k, v in A["arms"].items()}
g = A["group_bytes"]
res["bytes"] = dict(base_bytes=base_bytes, extra=by, arms59_extra={k: v["extra_bytes"] for k, v in A["arms"].items()},
                    max_diff=max(by.values()) - min(by.values()), group_bytes=g,
                    pass_=(max(by.values()) - min(by.values())) < g and
                    all(abs(by[k] - A["arms"][k]["extra_bytes"]) < 1 for k in by),
                    ref_bytes=wa.bytes({"base": 8}), bf16_bytes=wa.bytes({"base": 16}))
err = {}
for bits in (8, 3):
    num = sum(float((wa.q[bits][n].float() - wa.fp[n].float()).pow(2).sum()) for n in wa.mods)
    den = sum(float(wa.fp[n].float().pow(2).sum()) for n in wa.mods)
    err[bits] = (num / den) ** 0.5
res["weight_relerr"] = err
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
log(json.dumps({k: (v if k != "restore_all" else {"max": v["max"], "pass": v["pass_"]}) for k, v in res.items()})[:1500])
