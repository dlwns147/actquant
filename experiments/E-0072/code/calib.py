"""E-0072 anchored-scale calibration: 32 WikiText-2 (raw, test) windows of --T tokens (consecutive slices of the joined
text, as E-0054 / E-0064 cut their calibration), fp model, every window prefilled for --prefill tokens then fed one
token per step (teacher forcing) so the hook sees the prompt-end store and every decode store, as in generation.
Per (layer, value head): min / max of every stored fp state value -> asymmetric 2^bits-1 grid
(scale = (max - min) / qmax, zero = round(-min / scale)). Also records per-head range drift over the window
(min / max at store index buckets). usage: calib.py --model M --out anchor.pt [--n 32 --T 1024 --prefill 64 --bits 6]"""
import argparse, json, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import cache_utils
import arms72 as A

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=32)
p.add_argument("--T", type=int, default=1024)
p.add_argument("--prefill", type=int, default=64)
p.add_argument("--bits", type=int, default=6)
a = p.parse_args()
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="sdpa").eval()
wt = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"]
ids = tok("".join(wt), return_tensors="pt").input_ids[0][: a.n * a.T].view(a.n, a.T).cuda()
mn, mx, cnt = {}, {}, {}
tb = {}            # (layer, bucket) -> (min[H], max[H])
BK = (0, 1, 64, 256, 1 << 30)


class Obs:
    def __init__(self):
        self.t = {}

    def store(self, S, layer, is_prefill):
        if is_prefill or layer not in self.t:
            self.t[layer] = 0
        t = self.t[layer]; self.t[layer] = t + 1
        x = S.float()
        lo, hi = x.amin((0, 2, 3)), x.amax((0, 2, 3))
        mn[layer] = torch.minimum(mn[layer], lo) if layer in mn else lo
        mx[layer] = torch.maximum(mx[layer], hi) if layer in mx else hi
        b = max(i for i, v in enumerate(BK[:-1]) if t >= v)
        k = (layer, b)
        tb[k] = (torch.minimum(tb[k][0], lo), torch.maximum(tb[k][1], hi)) if k in tb else (lo, hi)
        return S


obs = Obs()
t0 = time.time()
with torch.no_grad(), A.patched(obs):
    cache = A.make_cache(model)
    out = model(input_ids=ids[:, : a.prefill], past_key_values=cache, use_cache=True)
    for j in range(a.prefill, a.T):
        out = model(input_ids=ids[:, j:j + 1], past_key_values=out.past_key_values, use_cache=True)
qmax = 2 ** a.bits - 1
scale = {l: ((mx[l] - mn[l]) / qmax).clamp_min(1e-8).cpu() for l in mn}
zero = {l: torch.round(-mn[l].cpu() / scale[l]) for l in mn}
rng = {l: (mx[l] - mn[l]).cpu() for l in mn}
drift = {f"{l}:{BK[b]}": {"min": v[0].cpu().tolist(), "max": v[1].cpu().tolist()} for (l, b), v in tb.items()}
torch.save({"bits": a.bits, "scale": scale, "zero": zero, "min": {l: v.cpu() for l, v in mn.items()},
            "max": {l: v.cpu() for l, v in mx.items()}, "n": a.n, "T": a.T, "prefill": a.prefill,
            "rule": "per (layer, value head) min/max over every stored fp state, 32 WikiText-2 test windows"}, a.out)
json.dump({"layers": sorted(mn), "secs": time.time() - t0, "range_bucket": drift,
           "scale_quantiles": torch.quantile(torch.cat(list(scale.values())), torch.tensor([0, .1, .5, .9, 1.])).tolist()},
          open(a.out.replace(".pt", ".json"), "w"))
print("calib ok", len(mn), "layers", round(time.time() - t0, 1), "s")
