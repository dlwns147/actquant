"""E-0063 sanity + known-answer contrast. Writes results/smoke/sanity.json and results/dev_ids.json.
 S1 rtn8 quantizer == hybridquant fake_quant(int8 g128 asym) exactly (random + heavy-tailed tensors)
 S2 pack/unpack round trip exact for every arm format (6/7/8-bit codes, 2-bit residual codes)
 S3 model: fp arm hook == no hook (prefill + 16 greedy decode logits, max |diff| = 0); rtn8 arm == hybridquant
    quantized_cache(state int8) logits exactly
 K  known answer (sub-step update erasure): a 128-value group on an 8-bit grid (fixed range), increment
    delta = 0.1 step added before every store, 200 stores. RTN re-rounds S + delta to S: accumulated drift erased,
    expected final error = 200 * 0.1 = 20 steps; Weyl dither: unbiased, expected |error| <= ~1 step.
    Registered difference (RTN error - Weyl error) expected ~ +20 steps (sign +).
"""
import json, math, random, sys
import torch
sys.path.insert(0, "/SSD/actquant_rloop/E-0054/hybridquant/src")
from hybridquant.quant import QuantSpec, fake_quant
import arms as A

OUT = "/SSD/actquant_rloop/work/rloop/experiments/E-0063/results"
res = {}
dev = torch.device("cuda")
torch.manual_seed(0)
# dev ids: 40 GSM8K train items, fixed seed
rng = random.Random(6340)
ids = sorted(rng.sample(range(7473), 40))
json.dump({"split": "train", "seed": 6340, "n": 40, "ids": ids}, open(f"{OUT}/dev_ids.json", "w"))

# S1
ok = True
for x in (torch.randn(4, 32, 128, 128, device=dev), torch.randn(2, 32, 128, 128, device=dev) ** 3 * 0.01):
    ref = fake_quant(x, QuantSpec(8, 128))
    q, s, z = A.quant(x.reshape(-1, 128), 8)
    ok &= torch.equal(A.deq(q, s, z).view(x.shape), ref)
res["S1_rtn8_equals_hybridquant"] = bool(ok)

# S2 via StateArm stores (measure at t=0)
S = torch.randn(2, 32, 128, 128, device=dev)
rt = {}
for name in ("rtn8", "weyl8", "ef8", "ef62", "weyl644"):
    arm = A.StateArm(name, hi_heads={0: [3, 7]}, measure_at=0)
    arm.store(S, 0, True)
    m = arm.measured[0]
    rt[name] = {"roundtrip_ok": m["roundtrip_ok"], "bits_per_value": m["bits_per_value"]}
res["S2_pack_roundtrip"] = rt

# K known answer
g = torch.linspace(-1, 1, 128, device=dev)[None]      # range fixed by the end points -> step = 2/255
step = 2 / 255
xs = {}
for name in ("rtn8", "weyl8"):
    arm = A.StateArm(name)
    x = g.clone()
    for t in range(201):
        y = x.clone()
        if t > 0:
            y[:, 1:-1] += 0.1 * step                   # interior values get the sub-step write
        y[:, 0], y[:, -1] = -1.0, 1.0                  # end points pin the group range -> same grid at every store
        x = arm.store(y.view(1, 1, 1, 128), 0, t == 0).view(1, 128)
    true = g.clone(); true[:, 1:-1] += 200 * 0.1 * step
    xs[name] = float(((x - true)[:, 1:-1] / step).abs().mean())
res["K_known_answer"] = {"expected_rtn_err_steps": 20.0, "rtn8_err_steps": xs["rtn8"], "weyl8_err_steps": xs["weyl8"],
                         "registered_diff_rtn_minus_weyl": xs["rtn8"] - xs["weyl8"], "expected_sign": "+",
                         "pass": abs(xs["rtn8"] - 20) < 1.0 and xs["weyl8"] < 1.5}

# S3 model identity
from transformers import AutoModelForCausalLM, AutoTokenizer
from hybridquant.hooks import HybridQuantConfig, quantized_cache, make_cache as hq_cache
M = "/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B"
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map="cuda").eval()
enc = tok(["Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May."],
          return_tensors="pt").to(dev)


@torch.no_grad()
def run(ctx, cache):
    with ctx:
        out = model(**enc, past_key_values=cache, use_cache=True)
        L = [out.logits[:, -1].float()]
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        for _ in range(16):
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            L.append(out.logits[:, -1].float()); nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    return torch.cat(L)


import contextlib
base = run(contextlib.nullcontext(), A.make_cache(model))
fp = run(A.patched(A.StateArm("fp")), A.make_cache(model))
r8 = run(A.patched(A.StateArm("rtn8")), A.make_cache(model))
hq = run(quantized_cache(HybridQuantConfig.uniform(16, 8)), hq_cache(model))
w8 = run(A.patched(A.StateArm("weyl8")), A.make_cache(model))
res["S3_fp_vs_nohook_maxabs"] = float((fp - base).abs().max())
res["S3_rtn8_vs_hybridquant_s8_maxabs"] = float((r8 - hq).abs().max())
res["S3_rtn8_vs_fp_maxabs"] = float((r8 - base).abs().max())
res["S3_weyl8_vs_fp_maxabs"] = float((w8 - base).abs().max())
res["pass"] = bool(res["S1_rtn8_equals_hybridquant"] and all(v["roundtrip_ok"] for v in rt.values())
                   and res["K_known_answer"]["pass"] and res["S3_fp_vs_nohook_maxabs"] == 0
                   and res["S3_rtn8_vs_hybridquant_s8_maxabs"] == 0)
json.dump(res, open(f"{OUT}/smoke/sanity.json", "w"), indent=1)
print(json.dumps(res, indent=1))
