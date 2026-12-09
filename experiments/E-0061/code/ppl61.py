"""E-0061 WikiText 32K PPL: E-0054's PACE no-separator protocol (pace_ppl2.py variant 'nojoin': wikitext-2-raw-v1
test lines joined with no separator, tokens from 16384, 8 windows of 32768). Each window is fed in 1024-token
teacher-forced calls on the cache (B=1); the cell's session (S8EF state store + KIVI) acts after every call, so later
chunks read the quantized KV / state. NLL over the 32767 next-token targets of each window. Rows -> <out>/rows_ppl.jsonl.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import DynamicCache  # noqa: E402

from common59 import load_model, log  # noqa: E402
from e61 import CELLS, Sess61, WeightSets, wkey, write_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cells", default="all")
ap.add_argument("--out", required=True)
ap.add_argument("--windows", type=int, default=8)
ap.add_argument("--seq", type=int, default=32768)
ap.add_argument("--chunk", type=int, default=1024)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
want = list(CELLS) if a.cells == "all" else a.cells.split(",")
model, tok, impl = load_model()
from datasets import load_dataset  # noqa: E402

txt = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"]
ids = tok("".join(txt), return_tensors="pt").input_ids[0]
START = 16384
n = min(a.windows, (len(ids) - START) // a.seq)
X = ids[START:START + n * a.seq].view(n, a.seq)
wkeys = []
for c in want:
    k = wkey(CELLS[c])
    if k not in wkeys:
        wkeys.append(k)
ws = WeightSets(model, wkeys, lazy=True)
want = sorted(want, key=lambda c: wkeys.index(wkey(CELLS[c])))  # one weight set on the GPU at a time
fname = os.path.join(a.out, "rows_ppl.jsonl")
done = set()
if os.path.exists(fname):
    for x in open(fname):
        r = json.loads(x)
        done.add((r["window"], r["cell"]))
log("tokens", len(ids), "windows", n, "cells", want)
for c in want:
    ws.set(wkey(CELLS[c]))
    for wi in range(n):
        if (wi, c) in done:
            continue
        t0 = time.time()
        w = X[wi].cuda()
        cache = DynamicCache(config=model.config)
        sess = Sess61(model, CELLS[c])
        tot, cnt, per_chunk = 0.0, 0, []
        with torch.no_grad():
            for s in range(0, a.seq, a.chunk):
                e = min(s + a.chunk, a.seq)
                out = model(input_ids=w[None, s:e], past_key_values=cache, use_cache=True)
                lg = out.logits[0]
                tgt_end = min(e + 1, a.seq)
                k = tgt_end - (s + 1)
                nll = sum(F.cross_entropy(lg[q:min(q + 256, k)].float(), w[s + 1 + q:s + 1 + min(q + 256, k)],
                                          reduction="sum").item() for q in range(0, k, 256))  # 256-row slices (r1 OOM)
                tot += nll
                cnt += k
                per_chunk.append(round(nll / k, 5))
                del out, lg
                sess.after_forward(cache, record=(s == 0))
        row = dict(task="ppl", cell=c, w=CELLS[c]["w"], wq=CELLS[c]["wq"], kv=CELLS[c]["kv"], state=CELLS[c]["state"],
                   window=wi, nll=tot / cnt, ppl=math.exp(tot / cnt), n_tok=cnt, nll_per_chunk=per_chunk,
                   sec=round(time.time() - t0, 1))
        write_jsonl(fname, [row])
        log(c, wi, round(row["ppl"], 4), f"{row['sec']}s")
        del cache, sess
        torch.cuda.empty_cache()
log("done")
