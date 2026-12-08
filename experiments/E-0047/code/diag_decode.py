"""E-0047 diagnostic: is the stock single-token decode path consistent with the one-shot forward? (tail NLL, top-1,
max |dlogit|) for: one-shot; prefill + one chunked call on the tail; prefill + token-by-token; fp32 model variant."""
import argparse
import json

import torch
import torch.nn.functional as F

from common import load, log, wiki_paragraphs

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen3.5-4B")
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--ctx", type=int, default=1024)
ap.add_argument("--tail", type=int, default=16)
a = ap.parse_args()
res = {}
from common import HybridQ, prefill
model, tok, impl = load(a.model)
ids = tok.encode("\n\n".join(wiki_paragraphs("validation")), add_special_tokens=False)[:1024]
cache, _ = prefill(model, torch.tensor([ids], device="cuda:0"))
lay = [l for l in cache.layers if torch.is_tensor(getattr(l, "keys", None)) and l.keys.numel() > 0]
s = HybridQ(model, {"kv": {i: (2, 2) for i, k in s_kinds.items() if k == "attention"} if (s_kinds := HybridQ(model, {}).kinds) else {}, "kv_group": 32, "kv_residual": 32})
k0 = lay[0].keys.clone()
s.snapshot(cache)
res["kv_check"] = dict(n_attn_cache_layers=len(lay), kv_done=s.kv_done, key_relchange=float((lay[0].keys - k0).norm() / k0.norm()),
                       cache_layer_types=sorted(set(type(l).__name__ for l in cache.layers)))
log(res["kv_check"])
del model, cache
torch.cuda.empty_cache()
for dt in ("bf16", "fp32"):
    model, tok, impl = load(a.model)
    if dt == "fp32":
        model = model.float()
    ids_all = tok.encode("\n\n".join(wiki_paragraphs("validation")), add_special_tokens=False)
    S = [ids_all[i * a.ctx:(i + 1) * a.ctx] for i in range(a.n)]
    R = {"oneshot": [], "chunk": [], "step": []}
    D = {"chunk": [], "step": []}
    T1 = {"chunk": [], "step": []}
    with torch.no_grad():
        for ids in S:
            x = torch.tensor([ids], device="cuda:0")
            full = model(input_ids=x).logits[0, -a.tail:].float()
            o = model(input_ids=x[:, :-a.tail], use_cache=True, logits_to_keep=1)
            c = o.past_key_values
            ch = model(input_ids=x[:, -a.tail:], past_key_values=c, use_cache=True).logits[0].float()
            o = model(input_ids=x[:, :-a.tail], use_cache=True, logits_to_keep=1)
            c = o.past_key_values
            st = torch.stack([model(input_ids=x[:, -a.tail + j: x.shape[1] - a.tail + j + 1], past_key_values=c,
                                    use_cache=True).logits[0, -1].float() for j in range(a.tail)])
            o = model(input_ids=x[:, :-a.tail], use_cache=True, logits_to_keep=1)
            c = o.past_key_values
            st2 = torch.stack([model(input_ids=x[:, -a.tail + j: x.shape[1] - a.tail + j + 1], past_key_values=c,
                                     use_cache=True).logits[0, -1].float() for j in range(a.tail)])
            D.setdefault("step_repeat", []).append(float((st2 - st).abs().max()))
            T1.setdefault("step_repeat", []).append(float((st2.argmax(-1) == st.argmax(-1)).float().mean()))
            tgt = x[0, -a.tail + 1:]
            for k, lg in (("oneshot", full), ("chunk", ch), ("step", st)):
                R[k].append(float(F.cross_entropy(lg[:-1], tgt)))
            for k, lg in (("chunk", ch), ("step", st)):
                D[k].append(float((lg - full).abs().max()))
                T1[k].append(float((lg.argmax(-1) == full.argmax(-1)).float().mean()))
    res[dt] = {k: sum(v) / len(v) for k, v in R.items()}
    res[dt].update({f"maxabs_{k}": max(v) for k, v in D.items()})
    res[dt].update({f"top1_{k}": sum(v) / len(v) for k, v in T1.items()})
    log(dt, res[dt])
    del model
    torch.cuda.empty_cache()
json.dump(res, open(a.out, "w"), indent=1)
