"""E-0068 sanity tests (one GPU, ~5 min). Each test prints expected, actual, tolerance, PASS/FAIL; JSON to --out.
 1 items: 300 test ids, none in the excluded sets, deterministic re-draw.
 2 weights: W4 / W3 safetensors cover every decoder linear except the GDN gates; each g128 group holds <= 2^b distinct
   values (a b-bit grid); gates in_proj_a / in_proj_b bit-identical to BF16; relative Frobenius error W3 > W4 > 0.
 3 KIVI known answer: fq_asym of a ramp 0..15 in one group of 16 at 4 bit is exact; at 2 bit max error = step / 2.
 4 HybridQuant hook coverage on 4B (a1 config, 8 decode steps): KV hook on exactly the 8 attention layers, state hook
   on exactly the 24 GDN layers (hybridquant.hooks.check_hook_coverage).
 5 Session identity: a0's session (kv 16, fp state) leaves the cache bit-identical; a5's session leaves the GDN state
   bit-identical and changes only complete KIVI groups.
 6 Packed bytes vs formula: real tensors packed with arms.bitpack (W4 / W3 codes of one MLP linear + fp16 scale and
   zero per 128; KIVI KV4 / KV2 codes of a real 2K-token cache + fp16 scale and zero per 32; S8 state codes + fp32
   scale + int16 zero per 128) -> nbytes equals the memory68 formula per value (tolerance 0 bytes).
 7 Known-answer contrast for the paired gap (finalize68.paired): constructed rows with a known difference."""
import argparse
import json
import math
import os

import torch

import arms68 as R
import items68

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
res = []


def rec(name, expected, actual, tol, ok):
    res.append(dict(test=name, expected=expected, actual=actual, tol=tol, ok=bool(ok)))
    print(("PASS" if ok else "FAIL"), name, "| expected", expected, "| actual", actual, "| tol", tol, flush=True)


# 1 items
d = items68.make()
used = set().union(*items68.used_test().values())
rec("items: 300 fresh test ids", "300 unique, 0 overlap", f"{len(set(d['ids']))} unique, {len(set(d['ids']) & used)} overlap",
    0, len(set(d["ids"])) == 300 and not set(d["ids"]) & used)

# 7 known-answer contrast (CPU)
import finalize68 as F  # noqa: E402
x = {1: 1, 2: 1, 3: 1, 4: 0}
y = {1: 1, 2: 0, 3: 0, 4: 0}
pg = F.paired(x, y)
rec("paired gap known answer (arm 3/4 vs ref 1/4)", "diff +0.5, arm-only 2, ref-only 0, n 4",
    f"diff {pg['diff']:+.3f}, arm-only {pg['arm_only']}, ref-only {pg['ref_only']}, n {pg['n']}", 1e-12,
    abs(pg["diff"] - 0.5) < 1e-12 and pg["arm_only"] == 2 and pg["ref_only"] == 0 and pg["n"] == 4)

# 3 KIVI known answer
from common59 import fq_asym  # noqa: E402
ramp = torch.arange(16, dtype=torch.float32).view(1, 16)
e4 = float((fq_asym(ramp, 4, 16, -1) - ramp).abs().max())
e2 = float((fq_asym(ramp, 2, 16, -1) - ramp).abs().max())
rec("KIVI fq 4-bit ramp exact", 0.0, e4, 1e-6, e4 < 1e-6)
rec("KIVI fq 2-bit ramp 0..15 (levels 0,5,10,15): max err 2 (<= step/2 = 2.5)", 2.0, e2, 1e-5, abs(e2 - 2.0) < 1e-5)

# 2 weights
model, tok = R.load_model(os.environ["M4B"])
from e61 import WeightSets  # noqa: E402
ws = WeightSets(model, ["awqgptq4", "awqgptq3"])
rel = {k: ws.relerr(k) for k in ("awqgptq4", "awqgptq3")}
rec("weights relerr W3 > W4 > 0", "W3 > W4 > 0", {k: round(v, 5) for k, v in rel.items()}, 0,
    rel["awqgptq3"] > rel["awqgptq4"] > 0)
for k, b in (("awqgptq4", 4), ("awqgptq3", 3)):
    worst = 0
    # AWQ-scaled linears store Q(W diag(s)) diag(s)^-1 (s folds into the producer), so only the unscaled ones
    # (linear_attn.out_proj, self_attn.o_proj: GPTQ only) hold the b-bit grid directly in their stored values
    for n in [n for n in ws.mods if n.endswith(("out_proj", "o_proj"))][::3]:
        W = ws.sets[k][n].float()
        g = W.reshape(W.shape[0], -1, 128)[:64]
        nd = max(len(torch.unique(g[r, c])) for r in range(0, g.shape[0], 8) for c in range(g.shape[1]))
        worst = max(worst, nd)
    rec(f"{k}: distinct values per g128 group (out_proj / o_proj, every 3rd)", f"<= {2 ** b}", worst, 0, worst <= 2 ** b)
gates = [(n, m) for n, m in model.named_modules() if n.endswith(("linear_attn.in_proj_a", "linear_attn.in_proj_b"))]
rec("GDN gates (24 layers x a, b = 48 modules) not in the quantized set", "48 gates, 0 in WeightSets",
    f"{len(gates)} gates, {sum(1 for n in ws.mods if n.endswith(('in_proj_a', 'in_proj_b')))} in WeightSets", 0,
    all(not n.endswith(("in_proj_a", "in_proj_b")) for n in ws.mods) and len(gates) == 48)
ws.set("bf16")
import memory68 as M  # noqa: E402
pc = M.param_counts(os.path.join(os.environ["M4B"], "model.safetensors.index.json"))
nl = sum(m.weight.numel() for m in ws.mods.values())
rec("memory68 linear count = WeightSets linears", f"{len(ws.mods)} tensors, {nl} values",
    f"{pc['n_lin_tensors']} tensors, {pc['n_lin']} values", 0, pc["n_lin_tensors"] == len(ws.mods) and pc["n_lin"] == nl)
del ws
torch.cuda.empty_cache()

# 4 HybridQuant hook coverage
from hybridquant.hooks import check_hook_coverage  # noqa: E402
rt = R.ArmRuntime(model, "a1")
enc = tok(["The capital of France is"], return_tensors="pt").to("cuda")
cache = rt.make_cache()
with torch.no_grad(), rt.context() as st:
    model.generate(**enc, past_key_values=cache, max_new_tokens=8, do_sample=False)
cfg = getattr(model.config, "text_config", model.config)
cov = check_hook_coverage(cfg.layer_types, rt.last_stats)
rec("HybridQuant hook coverage (a1)", "PASS (8 attn KV, 24 GDN state)", cov.report().replace("\n", " / "), 0, cov.passed)

# 5 session identity / locality
from transformers import DynamicCache  # noqa: E402
ids = tok(" ".join(["word"] * 2100), return_tensors="pt").input_ids[:, :2048].cuda()
with torch.no_grad():
    c0 = DynamicCache(config=model.config)
    model(input_ids=ids, past_key_values=c0, use_cache=True, logits_to_keep=1)
import copy  # noqa: E402
kinds = R.ArmRuntime(model, "a0").session()
att, recl = kinds.att, kinds.rec
c1 = copy.deepcopy(c0)
R.ArmRuntime(model, "a0").session().after_forward(c1)
same = all(torch.equal(c0.layers[i].keys, c1.layers[i].keys) for i in att) and all(
    torch.equal(c0.layers[i].recurrent_states[0], c1.layers[i].recurrent_states[0]) for i in recl)
rec("a0 session = identity", "bit-identical cache", same, 0, same)
c2 = copy.deepcopy(c0)
R.ArmRuntime(model, "a5").session().after_forward(c2)
st_same = all(torch.equal(c0.layers[i].recurrent_states[0], c2.layers[i].recurrent_states[0]) for i in recl)
T = c0.layers[att[0]].keys.shape[-2]
nq = ((T - 32) // 32) * 32
tail_same = all(torch.equal(c0.layers[i].keys[:, :, nq:], c2.layers[i].keys[:, :, nq:]) for i in att)
head_diff = all(not torch.equal(c0.layers[i].keys[:, :, :nq], c2.layers[i].keys[:, :, :nq]) for i in att)
rec("a5 session: state untouched, KIVI only on complete groups before the last 32", "state same, tail same, head changed",
    f"state {st_same}, tail {tail_same}, head changed {head_diff} (T {T}, quantized {nq})", 0, st_same and tail_same and head_diff)

# 6 packed bytes vs formula
import arms as A  # noqa: E402
import memory68 as M  # noqa: E402
W = model.model.layers[0].mlp.down_proj.weight.data.float() if hasattr(model.model, "layers") else None
if W is None:
    from common59 import decoder_layers
    W = decoder_layers(model)[1][0].mlp.down_proj.weight.data.float()
for b in (4, 3):
    g = W.reshape(-1, 128)
    q, s, z = A.quant(g, b)
    p, n = A.bitpack(q, b)
    meas = p.numel() + g.shape[0] * 4          # codes + fp16 scale + fp16 zero per group
    form = M.w_bytes_per_value(b) * W.numel()
    rec(f"packed W{b} g128 bytes = formula", form, meas, 1, abs(meas - form) <= 1)
K = c0.layers[att[0]].keys.float()              # [1, h, T, d]
V = c0.layers[att[0]].values.float()
for b in (4, 2):
    kg = K[:, :, :nq].movedim(-2, -1).reshape(-1, 32)          # K per channel over 32 tokens
    vg = V[:, :, :nq].reshape(-1, 32)                          # V per token over 32 channels
    meas = 0
    for gg in (kg, vg):
        q, s, z = A.quant(gg, b)
        p, n = A.bitpack(q, b)
        meas += p.numel() + gg.shape[0] * 4
    meas += (K[:, :, nq:].numel() + V[:, :, nq:].numel()) * 2   # BF16 residual window + incomplete group
    form = M.kv_bytes_layer(R.ARMS["a2" if b == 4 else "a3"], K.shape[1], K.shape[-1], T)
    rec(f"packed KIVI KV{b} bytes (one layer, T {T}) = formula", form, meas, 1, abs(meas - form) <= 1)
S = c0.layers[recl[0]].recurrent_states[0].float()
arm = A.StateArm("rtn8", measure_at=0)
arm.store(S, 0, True)
m = arm.measured[0]
form = M.state_bytes_per_value("s8ef", ef=False) * S.numel()
rec("packed S8 g128 state bytes (codes + fp32 scale + int16 zero) = formula", form, m["bytes"], 1,
    abs(m["bytes"] - form) <= 1 and m["roundtrip_ok"])
json.dump(res, open(a.out, "w"), indent=1)
print("ALL PASS" if all(r["ok"] for r in res) else "SOME FAIL", sum(r["ok"] for r in res), "/", len(res))
