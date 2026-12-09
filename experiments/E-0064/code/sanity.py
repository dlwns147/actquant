"""E-0064 sanity (E-0063 sanity.py + the counter-hash check). Writes results/smoke/sanity.json.
 S1 rtn8 quantizer == hybridquant fake_quant(int8 g128 asym) exactly (random + heavy-tailed tensors)
 S2 pack/unpack round trip exact + measured bits for every packed arm (rtn8, weyl8, ef8, ef62), both models' head counts
 K  known answer (sub-step update erasure): 128-value group, fixed 8-bit grid, +0.1 step before every store, 200 stores.
    RTN erases the drift: expected error 20 steps; Weyl (counter hash) unbiased: expected <= ~1 step.
    Registered-style difference (RTN error - Weyl error) expected ~ +19 (sign +).
 H  counter-hash Weyl phase == E-0063 table phase: identical integer codes at every store of every GDN layer on 1 GSM8K
    train item (prefill + 64 greedy decode steps), 4B and 2B; plus the hash version keeps no tensor between stores.
 S3 4B: fp arm hook == no hook (logits max |diff| 0); rtn8 arm == hybridquant quantized_cache(state int8) logits (0);
    recurrent state dtype at the store point (fp arm = FP32 state reference)."""
import contextlib, hashlib, json, math, sys
import torch
from hybridquant.quant import QuantSpec, fake_quant
import arms as A
import items as I

OUT = "/SSD/actquant_rloop/work/rloop/experiments/E-0064/results/smoke"
M = {"4B": "/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B", "2B": "/SSD/huggingface/Qwen/Qwen3.5-2B"}
res = {}
dev = torch.device("cuda")
torch.manual_seed(0)

ok = True
for x in (torch.randn(4, 32, 128, 128, device=dev), torch.randn(2, 32, 128, 128, device=dev) ** 3 * 0.01):
    ref = fake_quant(x, QuantSpec(8, 128))
    q, s, z = A.quant(x.reshape(-1, 128), 8)
    ok &= torch.equal(A.deq(q, s, z).view(x.shape), ref)
res["S1_rtn8_equals_hybridquant"] = bool(ok)

rt = {}
for H in (32, 16):
    S = torch.randn(2, H, 128, 128, device=dev)
    for name in ("rtn8", "weyl8", "ef8", "ef62"):
        arm = A.StateArm(name, measure_at=0)
        arm.store(S, 0, True)
        m = arm.measured[0]
        rt[f"{name}_H{H}"] = {"roundtrip_ok": m["roundtrip_ok"], "bits_per_value": m["bits_per_value"]}
res["S2_pack_roundtrip"] = rt

g = torch.linspace(-1, 1, 128, device=dev)[None]
step = 2 / 255
xs = {}
for name in ("rtn8", "weyl8"):
    arm = A.StateArm(name)
    x = g.clone()
    for t in range(201):
        y = x.clone()
        if t > 0:
            y[:, 1:-1] += 0.1 * step
        y[:, 0], y[:, -1] = -1.0, 1.0
        x = arm.store(y.view(1, 1, 1, 128), 0, t == 0).view(1, 128)
    true = g.clone(); true[:, 1:-1] += 200 * 0.1 * step
    xs[name] = float(((x - true)[:, 1:-1] / step).abs().mean())
res["K_known_answer"] = {"expected_rtn_err_steps": 20.0, "tolerance_rtn": 1.0, "weyl_bound_steps": 1.5,
                         "rtn8_err_steps": xs["rtn8"], "weyl8_err_steps": xs["weyl8"],
                         "diff_rtn_minus_weyl": xs["rtn8"] - xs["weyl8"], "expected_sign": "+",
                         "pass": abs(xs["rtn8"] - 20) < 1.0 and xs["weyl8"] < 1.5}

from transformers import AutoModelForCausalLM, AutoTokenizer
from hybridquant.hooks import HybridQuantConfig, quantized_cache, make_cache as hq_cache
item = I.load("train", I.ids_for("train")[:1])[0]


@torch.no_grad()
def run(model, enc, ctx, cache, steps=16):
    with ctx:
        out = model(**enc, past_key_values=cache, use_cache=True)
        L = [out.logits[:, -1].float()]
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        for _ in range(steps):
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            L.append(out.logits[:, -1].float()); nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    return torch.cat(L)


res["H_hash_equals_table"] = {}
for tag, path in M.items():
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    prompt = tok.apply_chat_template([{"role": "user", "content": item[1]}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=True)
    enc = tok([prompt], return_tensors="pt").to(dev)
    logs, logits = {}, {}
    for mode in ("table", "hash"):
        arm = A.StateArm("weyl8", phase_mode=mode, log_codes=True)
        logits[mode] = run(model, enc, A.patched(arm), A.make_cache(model), steps=64)
        logs[mode] = arm.code_log
        if mode == "hash":
            persist = len(arm.phase)
    same = len(logs["table"]) == len(logs["hash"]) and all(
        a[0] == b[0] and a[1] == b[1] and torch.equal(a[2], b[2]) for a, b in zip(logs["table"], logs["hash"]))
    hsh = hashlib.sha256(b"".join(c[2].numpy().tobytes() for c in logs["hash"])).hexdigest()[:16]
    res["H_hash_equals_table"][tag] = {"item": f"train:{item[0]}", "stores_compared": len(logs["hash"]),
                                       "layers": len({c[0] for c in logs["hash"]}), "codes_identical": bool(same),
                                       "logits_maxabs": float((logits["table"] - logits["hash"]).abs().max()),
                                       "codes_sha16": hsh, "persistent_phase_tensors_hash_mode": persist}
    if tag == "4B":
        enc2 = tok(["Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May."],
                   return_tensors="pt").to(dev)
        seen = {}
        class Probe(A.StateArm):
            def store(self, S, layer, is_prefill):
                seen.setdefault("dtype", str(S.dtype)); seen.setdefault("shape", list(S.shape))
                return super().store(S, layer, is_prefill)
        base = run(model, enc2, contextlib.nullcontext(), A.make_cache(model))
        fp = run(model, enc2, A.patched(Probe("fp")), A.make_cache(model))
        r8 = run(model, enc2, A.patched(A.StateArm("rtn8")), A.make_cache(model))
        hq = run(model, enc2, quantized_cache(HybridQuantConfig.uniform(16, 8)), hq_cache(model))
        res["S3_fp_vs_nohook_maxabs"] = float((fp - base).abs().max())
        res["S3_rtn8_vs_hybridquant_s8_maxabs"] = float((r8 - hq).abs().max())
        res["S3_rtn8_vs_fp_maxabs"] = float((r8 - base).abs().max())
        res["S3_state_dtype_shape_at_store"] = seen
    del model; torch.cuda.empty_cache()

res["pass"] = bool(res["S1_rtn8_equals_hybridquant"] and all(v["roundtrip_ok"] for v in rt.values())
                   and res["K_known_answer"]["pass"] and res["S3_fp_vs_nohook_maxabs"] == 0
                   and res["S3_rtn8_vs_hybridquant_s8_maxabs"] == 0
                   and all(v["codes_identical"] and v["persistent_phase_tensors_hash_mode"] == 0
                           for v in res["H_hash_equals_table"].values())
                   and res["S3_state_dtype_shape_at_store"].get("dtype") == "torch.float32")
json.dump(res, open(f"{OUT}/sanity.json", "w"), indent=1)
print(json.dumps(res, indent=1))
