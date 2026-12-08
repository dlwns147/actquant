"""E-0047 Part A: quantizer unit test, FP16 parity of the HybridQ path, and W / KV / state fake-quant sanity (NLL)."""
import argparse
import json
import os

import torch

from common import HybridQ, load, log, prefill, wiki_paragraphs
from model.hybrid import fq_asym, quantize_weights

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="Qwen3.5-4B,Nemotron-3-Nano-4B")
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--ctx", type=int, default=1024)
ap.add_argument("--tail", type=int, default=16)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
res = {"unit_test": {}, "models": {}}

# 1. quantizer unit test: |x - Q(x)| <= scale/2 per group; 16 bits = identity
torch.manual_seed(0)
x = torch.randn(4, 8, 128, 128, device="cuda") * 3
for b in (2, 4, 8):
    q = fq_asym(x, b, 128, -2)
    xg = x.movedim(-2, -1)
    sc = (xg.amax(-1, keepdim=True) - xg.amin(-1, keepdim=True)) / (2 ** b - 1)
    err = (q - x).abs().movedim(-2, -1)
    res["unit_test"][f"b{b}_max_err_over_halfscale"] = float((err / (sc / 2)).max())
    res["unit_test"][f"b{b}_levels_max"] = int(torch.unique(q[0, 0, :, 0]).numel())
res["unit_test"]["b16_identity"] = bool(torch.equal(fq_asym(x, 16, 128, -2), x))
log("unit", res["unit_test"])


def segs(tok, n, L):
    paras = wiki_paragraphs("validation")
    text = "\n\n".join(paras)
    ids = tok.encode(text, add_special_tokens=False)
    return [ids[i * L:(i + 1) * L] for i in range(n)]


@torch.no_grad()
def incremental(model, ids, tail, cfg=None, use_q=True):
    """prefill ids[:-tail] FP, then step the last tail tokens one at a time; returns logits predicting ids[-tail+1:]."""
    dev = "cuda:0"
    cache, _ = prefill(model, torch.tensor([ids[:-tail]], device=dev))
    outs = []
    if use_q:
        s = HybridQ(model, cfg or {})
        s.snapshot(cache)
        for t in ids[-tail:]:
            outs.append(s.step(torch.tensor([[t]], device=dev), cache)[0])
    else:
        for t in ids[-tail:]:
            o = model(input_ids=torch.tensor([[t]], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
            outs.append(o.logits[0, -1].float())
    return torch.stack(outs)


def nll_of(lg, ids, tail):
    tgt = torch.tensor(ids[-tail + 1:], device=lg.device)
    return float(torch.nn.functional.cross_entropy(lg[:-1], tgt))


for name in a.models.split(","):
    model, tok, impl = load(name)
    s0 = HybridQ(model, {})
    kinds = s0.kinds
    rec = [i for i, k in kinds.items() if k == "recurrent"]
    att = [i for i, k in kinds.items() if k == "attention"]
    R = {"attn_impl": impl, "class": type(model).__name__, "n_layers": len(kinds), "recurrent_layers": rec,
         "attention_layers": att, "state_key_dim": s0.key_dim}
    S = segs(tok, a.n, a.ctx)
    # state shape
    cache, _ = prefill(model, torch.tensor([S[0][:256]], device="cuda:0"))
    shapes = {i: list(cache.layers[i].recurrent_states[0].shape) for i in rec[:1]}
    R["state_shape_example"] = shapes
    R["state_dtype"] = str(cache.layers[rec[0]].recurrent_states[0].dtype)
    del cache
    # 2. parity
    pd, ref_d, top1 = [], [], []
    for ids in S:
        a1 = incremental(model, ids, a.tail, use_q=False)               # stock, same calls
        a2 = incremental(model, ids, a.tail, cfg={}, use_q=True)        # HybridQ, all FP
        full = model(input_ids=torch.tensor([ids], device="cuda:0")).logits[0, -a.tail:].float()  # one-shot stock
        pd.append(float((a1 - a2).abs().max()))
        ref_d.append(float((full - a2).abs().max()))
        top1.append(float((full.argmax(-1) == a2.argmax(-1)).float().mean()))
    R["parity_wrapper_vs_stock_maxabs"] = max(pd)
    R["parity_pass_1e-3"] = max(pd) <= 1e-3
    R["oneshot_vs_incremental_maxabs"] = max(ref_d)
    R["oneshot_vs_incremental_top1_agree"] = sum(top1) / len(top1)
    log(name, "parity", R["parity_wrapper_vs_stock_maxabs"], "oneshot-vs-incr", R["oneshot_vs_incremental_maxabs"])
    # 3. sanity NLL on the tail tokens (state / KV arms; weights last since in place)
    arms = {"fp": {}}
    for b in (8, 6, 4, 3, 2):
        arms[f"state{b}_wb"] = {"state": {i: b for i in rec}, "regime": "writeback"}
    arms["state4_snap"] = {"state": {i: 4 for i in rec}, "regime": "snapshot"}
    arms["state2_snap"] = {"state": {i: 2 for i in rec}, "regime": "snapshot"}
    for b in (4, 2):
        arms[f"kv{b}"] = {"kv": {i: (b, b) for i in att}, "kv_residual": 32, "kv_group": 32}
    nll = {}
    relerr = {}
    for an, cfg in arms.items():
        v = []
        for ids in S:
            s = HybridQ(model, cfg)
            v.append(nll_of(incremental(model, ids, a.tail, cfg=cfg), ids, a.tail))
        nll[an] = sum(v) / len(v)
        log(name, an, nll[an])
    # per-layer state relative error at the snapshot (4 bit), as recorded in the runs
    cache, _ = prefill(model, torch.tensor([S[0][:-a.tail]], device="cuda:0"))
    s = HybridQ(model, {"state": {i: 4 for i in rec}})
    s.snapshot(cache, record=True)
    relerr = s.stats["state_relerr"]
    del cache
    for b in (8, 4):
        quantize_weights(model, b, 128)
        v = [nll_of(incremental(model, ids, a.tail, cfg={}), ids, a.tail) for ids in S]
        nll[f"w{b}_rtn"] = sum(v) / len(v)
        log(name, f"w{b}", nll[f"w{b}_rtn"])
        del model
        torch.cuda.empty_cache()
        model, tok, impl = load(name)
    R["tail_nll"] = nll
    R["state4_relerr_by_layer"] = relerr
    res["models"][name] = R
    del model
    torch.cuda.empty_cache()
    json.dump(res, open(os.path.join(a.out, "partA.json"), "w"), indent=1)
json.dump(res, open(os.path.join(a.out, "partA.json"), "w"), indent=1)
log("done")
