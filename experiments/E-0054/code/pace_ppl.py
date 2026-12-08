"""E-0054 PACE-4/8 32K perplexity with statequant (reference path).

Follows statequant's examples/presets_loss.py (the repo has no 32K PPL script): WikiText-103 test joined with '\\n'
(the WikiText-2 and WikiText-103 test splits are the same text; only wikitext-2-raw-v1 is cached offline), calibration
on the first 8 x 2048 tokens, then disjoint windows of --seq tokens, one prompt-path forward each (no cache) under
sq.apply(model, preset). PPL = exp(token-weighted mean NLL). Logits are computed in chunks (32K x 248K vocab).
One JSON line per (preset, window) plus a summary line per preset.
"""
import argparse, json, math, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import statequant as sq

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--presets", default="none,pace48")
p.add_argument("--seq", type=int, default=32768)
p.add_argument("--windows", type=int, default=0, help="0 = every full window")
p.add_argument("--out", required=True)
a = p.parse_args()

from datasets import load_dataset
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
ids = tok("\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"]), return_tensors="pt").input_ids[0]
cs = 2048
calib = ids[:8 * cs].view(8, cs)
n_full = (len(ids) - 8 * cs) // a.seq
n = n_full if a.windows <= 0 else min(a.windows, n_full)
x = ids[8 * cs:8 * cs + n * a.seq].view(n, a.seq)
print(f"{len(ids)} test tokens; {n} windows of {a.seq}", flush=True)


@torch.no_grad()
def window_nll(w):
    h = model.model(input_ids=w[None].cuda(), use_cache=False).last_hidden_state[0]
    tot = 0.0
    for s in range(0, h.shape[0] - 1, 4096):
        e = min(s + 4096, h.shape[0] - 1)
        lg = model.lm_head(h[s:e]).float()
        tot += F.cross_entropy(lg, w[s + 1:e + 1].cuda(), reduction="sum").item()
    return tot, h.shape[0] - 1


f = open(a.out, "a")
for name in a.presets.split(","):
    t0 = time.time()
    q = None if name == "none" else sq.PRESETS[name]()
    if q is not None and q.needs_calibration:
        q = sq.calibrate(model, q, calib, period=getattr(q, "calibration_period", 256)) or q
    rep = sq.report(model, q) if q is not None else sq.report(model, sq.Identity(32), sq.per_token())
    tot_all, n_all = 0.0, 0
    for i in range(n):
        tw = time.time()
        if q is None:
            tot, k = window_nll(x[i])
        else:
            with sq.apply(model, q):
                tot, k = window_nll(x[i])
        tot_all += tot; n_all += k
        row = dict(kind="window", model=a.model, preset=name, window=i, seq=a.seq, nll=tot / k, ppl=math.exp(tot / k),
                   n_tok=k, sec=time.time() - tw)
        f.write(json.dumps(row) + "\n"); f.flush(); print(json.dumps(row), flush=True)
    row = dict(kind="summary", model=a.model, preset=name, seq=a.seq, windows=n, nll=tot_all / n_all,
               ppl=math.exp(tot_all / n_all), n_tok=n_all, sec=time.time() - t0,
               report={k: (v if isinstance(v, (int, float, str)) else repr(v)) for k, v in rep.items()})
    f.write(json.dumps(row) + "\n"); f.flush(); print(json.dumps(row), flush=True)
