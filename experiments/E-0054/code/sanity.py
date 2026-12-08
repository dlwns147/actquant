"""E-0054 sanity: identity quantizers equal the unpatched model exactly (prefill + greedy decode logits).

(a) hybridquant: quantized_cache(16/16) with the hooks installed vs no hooks; plus hook coverage at KV4/S8 (every
    attention and GDN layer fires).
(b) statequant: sq.apply(model, sq.Identity()) vs unpatched (the repo claims bit-for-bit identity).
Writes one JSON line per check to the --out file.
"""
import argparse, json, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--gen", type=int, default=32)
a = p.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
q = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"
prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                 enable_thinking=True)
ids = tok(prompt, return_tensors="pt").input_ids.cuda()


@torch.no_grad()
def run(cache_fn=None):
    cache = cache_fn() if cache_fn else None
    out = model(input_ids=ids, use_cache=True, past_key_values=cache)
    pkv, lg = out.past_key_values, [out.logits[:, -1].float()]
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    toks = []
    for _ in range(a.gen):
        toks.append(int(nxt))
        out = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        lg.append(out.logits[:, -1].float())
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    return torch.cat(lg), toks


rows = []
ref, ref_toks = run()
from hybridquant.hooks import HybridQuantConfig, QuantStats, quantized_cache, make_cache, check_hook_coverage

st = QuantStats()
with quantized_cache(HybridQuantConfig.uniform(16, 16), st):
    idn, idn_toks = run(lambda: make_cache(model))
rows.append(dict(check="hybridquant_identity_16bit", max_abs_logit_diff=float((idn - ref).abs().max()),
                 tokens_equal=idn_toks == ref_toks, expected=0.0, tolerance=0.0, hook_calls=st.summary()))
st = QuantStats()
with quantized_cache(HybridQuantConfig.uniform(4, 8), st):
    q48, q48_toks = run(lambda: make_cache(model))
cov = check_hook_coverage(model.config.get_text_config().layer_types, st)
rows.append(dict(check="hybridquant_hook_coverage_kv4_s8", passed=cov.passed, report=cov.report(),
                 max_abs_logit_diff_vs_bf16=float((q48 - ref).abs().max()), tokens_equal=q48_toks == ref_toks))

import statequant as sq

with sq.apply(model, sq.Identity()):
    sid, sid_toks = run()
rows.append(dict(check="statequant_identity_default_schedule(int8 decode buffer)",
                 max_abs_logit_diff=float((sid - ref).abs().max()), tokens_equal=sid_toks == ref_toks,
                 note="default Schedule buffers k/v at int8 between roundings: not an identity"))
for name, sch in [("statequant_identity_no_buffer_prefill_end_decode1", sq.Schedule(prefill=1 << 30, decode=1, buffer_bits=0)),
                  ("statequant_identity_no_buffer_p256_d4(repo test)", sq.Schedule(prefill=256, decode=4, buffer_bits=0))]:
    with sq.apply(model, sq.Identity(), sch):
        sid, sid_toks = run()
    rows.append(dict(check=name, max_abs_logit_diff=float((sid - ref).abs().max()),
                     tokens_equal=sid_toks == ref_toks, expected=0.0, tolerance=0.0))
with sq.apply(model, sq.pace4()):
    sp4, sp4_toks = run()
rows.append(dict(check="statequant_pace4_changes_logits", max_abs_logit_diff_vs_bf16=float((sp4 - ref).abs().max()),
                 tokens_equal=sp4_toks == ref_toks))
with open(a.out, "a") as f:
    for r in rows:
        r.update(model=a.model, time=time.time())
        f.write(json.dumps(r) + "\n")
        print(json.dumps(r))
print("ref tokens:", tok.decode(ref_toks))
