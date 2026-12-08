"""E-0049 fix round (audit_2): teacher-forced NLL / KL of the byte-matched GGA arms on the SAVED FP thinking traces
(results/trace/shard*.jsonl, 200 MATH-500 items). Same writeback path, quantizer and per-row metrics as run.py's tf
phase. Arms in one batch: fp (KL reference), uni4, gga4 (nominal, reproduction check), gga4_bm, gga4_bm_eq, uni6,
gga6_bm. gga6_bm_eq is identical to gga6_eq (alloc_bytes.json same_as_nominal) and is not rerun.
Items: all saved traces sorted by idx, shard k/n by position."""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from common49 import EXP, WB, install, load, load_w, log, set_arms, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--shard", default="0/1")
ap.add_argument("--res", default=EXP + "/results")
ap.add_argument("--out", default=None)
ap.add_argument("--n_items", type=int, default=0, help="0 = all items of this shard")
ap.add_argument("--max_tok", type=int, default=0, help="0 = full trace (smoke may cut)")
a = ap.parse_args()
K, NSH = [int(x) for x in a.shard.split("/")]
out_dir = a.out or os.path.join(a.res, "tf_bm")
os.makedirs(out_dir, exist_ok=True)
ARMS = ["fp", "uni4", "gga4", "gga4_bm", "gga4_bm_eq", "uni6", "gga6_bm"]
BINS = [(0, 256), (256, 1024), (1024, 100000)]
model, tok, impl = load()
layers, REC = install(model)
dev = "cuda:0"
AB = json.load(open(os.path.join(a.res, "calib", "alloc_bytes.json")))
AL = json.load(open(os.path.join(a.res, "calib", "alloc.json")))
assert AL["rec_layers"] == REC
H = AL["heads"]
tables = {"fp": {l: [32] * H for l in REC}, "uni4": {l: [4] * H for l in REC}, "uni6": {l: [6] * H for l in REC}}
tables["gga4"] = {l: AL["alloc"]["gga4"][i] for i, l in enumerate(REC)}
for nm in ("gga4_bm", "gga4_bm_eq", "gga6_bm"):
    tables[nm] = {l: AB["alloc"][nm][i] for i, l in enumerate(REC)}
set_arms(ARMS, tables, REC, load_w(os.path.join(a.res, "calib", "w.pt"), REC))
log("arms", ARMS, "attn", impl, {k: AB["accounting"][k]["total"] for k in ARMS if k in AB["accounting"]})

traces = []
for f in sorted(glob.glob(os.path.join(a.res, "trace", "shard*.jsonl"))):
    traces += [json.loads(x) for x in open(f) if x.strip()]
traces.sort(key=lambda r: r["idx"])
mine = [t for i, t in enumerate(traces) if i % NSH == K]
if a.n_items:
    mine = mine[: a.n_items]
f = os.path.join(out_dir, f"shard{K}.jsonl")
open(f, "w").close()
N = len(ARMS)
log("traces", len(traces), "mine", len(mine))
for k, tr in enumerate(mine):
    P, G = tr["prompt_ids"], tr["gen_ids"]
    if a.max_tok:
        G = G[: a.max_tok]
    if len(G) < 2:
        continue
    ids = torch.tensor([P + G], device=dev).expand(N, -1).contiguous()
    WB.reset(len(P))
    WB.active = True
    t0 = time.time()
    with torch.no_grad():
        lg = model(input_ids=ids, use_cache=False, logits_to_keep=len(G) + 1).logits[:, :-1]
    WB.active = False
    tgt = torch.tensor(G, device=dev)
    lpf = torch.log_softmax(lg[0].float(), -1)
    top_fp = lpf.argmax(-1)
    rows = []
    for i, arm in enumerate(ARMS):
        lpa = lpf if i == 0 else torch.log_softmax(lg[i].float(), -1)
        nll = -lpa.gather(1, tgt[:, None])[:, 0]
        kl = (lpf.exp() * (lpf - lpa)).sum(-1).clamp_min(0)
        top = lpa.argmax(-1)
        srt = lpa.topk(2, -1).values
        r = dict(phase="tf_bm", idx=tr["idx"], arm=arm, n_tok=len(G), finished=tr["finished"],
                 nll=float(nll.mean()), kl=float(kl.mean()), top1_fp=float((top == top_fp).float().mean()),
                 top1_tgt=float((top == tgt).float().mean()), margin_top12=float((srt[:, 0] - srt[:, 1]).mean()),
                 p_tgt=float((-nll).exp().mean()), bits_per_value=AB["accounting"].get(arm, {}).get("total", 32.0),
                 relerr_S0=float(np.mean([v[i] for v in WB.relerr.values()])))
        for lo, hi in BINS:
            if len(G) > lo:
                r[f"nll_{lo}"] = float(nll[lo:hi].mean())
                r[f"kl_{lo}"] = float(kl[lo:hi].mean())
        rows.append(r)
        del lpa
    write_jsonl(f, rows)
    del lg, lpf
    torch.cuda.empty_cache()
    log("tf_bm", k, tr["idx"], len(G), f"{time.time() - t0:.1f}s", {r["arm"]: round(r["nll"], 4) for r in rows})
log("done")
