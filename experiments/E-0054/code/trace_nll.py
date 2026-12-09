"""E-0054 trace NLL of statequant's GGA@4 and STEPQuant@4 on E-0049's FP traces (same items, same tokens).

E-0049's scorer: per item the FP greedy thinking trace (prompt_ids + gen_ids, <= 2048 generated tokens) is teacher-
forced; the state is full precision through the prompt and re-rounded at every generated token; per-item mean NLL of
gen_ids. Here the same is done through the cache: one prompt call, then each gen token fed as a single-token decode
call under sq.apply(model, preset) (GGA: prefill 'end' = rounded at the prompt end, every decoded token re-rounded;
STEPQuant preset 'stepquant4': every state write rounded, prompt included). Arm 'fp' = unpatched model, same loop.
Calibration: GGA as its preset docstring (32 x 2048 WikiText-2 train tokens, forward + backward); STEPQuant as the
preset needs.
Writes one JSON line per (arm, item) and per-token NLL arrays to an .npz.
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import statequant as sq

E49 = "/SSD/actquant_rloop/work/rloop/experiments/E-0049/results/trace"
p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--arms", default="fp,gga4,stepquant4")
p.add_argument("--n_items", type=int, default=50)
p.add_argument("--shard", type=int, default=0)
p.add_argument("--n_shards", type=int, default=1)
p.add_argument("--max_gen", type=int, default=0, help="smoke only: cut traces to this many gen tokens")
p.add_argument("--out", required=True)
a = p.parse_args()

traces = sorted((json.loads(l) for k in range(6) for l in open(f"{E49}/shard{k}.jsonl")), key=lambda r: r["idx"])
traces = [t for t in traces if len(t["gen_ids"]) >= 2][:a.n_items][a.shard::a.n_shards]
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()


def make(arm):
    if arm == "fp":
        return None
    if arm == "gga4":
        q = sq.gga(4)
    elif arm == "stepquant4":
        q = sq.PRESETS["stepquant4"]()
    else:
        raise ValueError(arm)
    if q.needs_calibration:
        from datasets import load_dataset
        ids = tok("\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"]),
                  return_tensors="pt").input_ids[0]
        t0 = time.time()
        if arm == "stepquant4":  # calibrate() calls finalize() on CPU (torch fit, hours); the repo's fused fit runs on CUDA
            import functools
            q.finalize = functools.partial(q.finalize, device="cuda")
        q = sq.calibrate(model, q, ids[:32 * 2048].view(32, 2048)) or q
        print(f"calibrated {arm} in {time.time() - t0:.0f}s", flush=True)
    return q


@torch.no_grad()
def tf_decode(P, G):
    out = model(input_ids=torch.tensor([P], device="cuda"), use_cache=True)
    pkv, lg = out.past_key_values, [out.logits[0, -1].float()]
    for t in G[:-1]:
        out = model(input_ids=torch.tensor([[t]], device="cuda"), past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        lg.append(out.logits[0, -1].float())
    lp = torch.log_softmax(torch.stack(lg), -1)
    tgt = torch.tensor(G, device="cuda")
    return -lp.gather(1, tgt[:, None])[:, 0], lp.argmax(-1) == tgt


f = open(a.out, "a")
arrs = {}
for arm in a.arms.split(","):
    q = make(arm)
    rep = sq.report(model, q) if q is not None else {}
    for tr in traces:
        P, G = tr["prompt_ids"], tr["gen_ids"][:a.max_gen or None]
        t0 = time.time()
        if q is None:
            nll, top = tf_decode(P, G)
        else:
            with sq.apply(model, q):
                nll, top = tf_decode(P, G)
        r = dict(arm=arm, idx=tr["idx"], n_tok=len(G), finished=tr["finished"], nll=float(nll.mean()),
                 top1_tgt=float(top.float().mean()), sec=time.time() - t0, model=os.path.basename(a.model),
                 resident_bits_per_value=rep.get("resident_bits_per_value"))
        for lo, hi in [(0, 256), (256, 1024), (1024, 2048)]:
            if len(G) > lo:
                r[f"nll_{lo}"] = float(nll[lo:hi].mean())
        arrs[f"{arm}__{tr['idx']}"] = nll.half().cpu().numpy()
        f.write(json.dumps(r) + "\n"); f.flush(); print(json.dumps(r), flush=True)
np.savez_compressed(a.out.replace(".jsonl", ".npz"), **arrs)
