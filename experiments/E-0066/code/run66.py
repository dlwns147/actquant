"""E-0066 runner: one model x one cell x one mode x one decoder over the E-0066 GSM8K TRAIN items.

Cells (2B quantized cells change ONE factor, the rest BF16):
  bf16 : BF16 weights, BF16 KV, native GDN state
  w3   : E-0061 r2 AWQ+GPTQ W3 g128 weights (/SSD/actquant_rloop/E-0061/qweights/w3.safetensors via e61.WeightSets; gates BF16)
  kv2  : E-0061 KIVI KV2 (e61.Sess61 cell kv=2, state bf16): K per-channel / V per-token groups of 32, last 32 tokens BF16,
         applied after every forward call (logits processor, as E-0061 gsm61.py)
  rtn8 : E-0063 / E-0064 S8 RTN GDN-state arm (arms.StateArm('rtn8') through arms.patched, every store)
Decoders: sample = E-0064 sampler.SeededSampler (T 1.0, top_p 0.95, top_k 20, seed 64000 + item; forced through
generate's greedy step); greedy = argmax (BF16 only), signals recorded by GreedyRec.
Modes: think (enable_thinking True; one long run, lower caps read by truncation in finalize), nothink (enable_thinking
False). Per step: wall time stamp (StepClock, after the signal processor's host sync) for the cap pricing.
Writes <out>.jsonl (one row per item, full generated ids through the stop), <out>.traces.npz (per-step margin, entropy,
sampled-token prob) and <out>.info.json (batches, per-step clock, peak memory)."""
import argparse, json, os, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList
import scorer as S
import score66
import items66
from sampler import SeededSampler, SEED_BASE, TEMP, TOPK, TOPP, MINP

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
p = argparse.ArgumentParser()
p.add_argument("--model_tag", required=True, choices=["2B", "4B"])
p.add_argument("--cell", required=True, choices=["bf16", "w3", "kv2", "rtn8"])
p.add_argument("--mode", required=True, choices=["think", "nothink"])
p.add_argument("--decoder", required=True, choices=["sample", "greedy"])
p.add_argument("--max_new", type=int, required=True)
p.add_argument("--bs", type=int, default=50)
p.add_argument("--n", type=int, default=None, help="first n items (smoke)")
p.add_argument("--out", required=True)
a = p.parse_args()
assert a.decoder == "sample" or a.cell == "bf16", "greedy for BF16 only"
assert a.cell == "bf16" or a.model_tag == "2B", "quantized cells on 2B only"

MP = os.environ["M2B"] if a.model_tag == "2B" else os.environ["M4B"]
ids = items66.ids()
ids = ids[: a.n] if a.n else ids
probs = items66.load(ids)
tok = AutoTokenizer.from_pretrained(MP)
model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
for q in model.parameters():
    q.requires_grad_(False)
tok.padding_side = "left"
assert tok.pad_token_id == S.EOT and tok.eos_token_id == S.IM_END
assert tok.convert_tokens_to_ids("</think>") == S.THINK_END
info = {"model": MP, "model_tag": a.model_tag, "cell": a.cell, "mode": a.mode, "decoder": a.decoder,
        "max_new": a.max_new, "bs": a.bs, "ids": ids,
        "sampler": {"temperature": TEMP, "top_k": TOPK, "top_p": TOPP, "min_p": MINP, "seed": f"{SEED_BASE} + item idx"}
        if a.decoder == "sample" else "greedy argmax"}

state_arm = None
if a.cell == "w3":
    from e61 import WeightSets
    ws = WeightSets(model, ["awqgptq3"])
    ws.set("awqgptq3")
    info["w3"] = {"sha16_first16MiB": ws.sha.get("awqgptq3"), "relerr_frob": ws.relerr("awqgptq3"),
                  "n_linears": len(ws.mods)}
elif a.cell == "rtn8":
    import arms as A
    state_arm = A.StateArm("rtn8", measure_at=64)


class GreedyRec(LogitsProcessor):
    def __init__(self):
        self.ent, self.top1, self.marg = [], [], []

    def __call__(self, input_ids, scores):
        s = scores.float()
        lp = torch.log_softmax(s, -1)
        self.ent.append((-(lp.exp() * lp).sum(-1)).cpu())
        self.top1.append(lp.max(-1).values.exp().cpu())
        tv = torch.topk(s, 2, -1).values
        self.marg.append((tv[:, 0] - tv[:, 1]).cpu())
        return scores


class StepClock(LogitsProcessor):
    def __init__(self, t0):
        self.t0, self.t = t0, []

    def __call__(self, input_ids, scores):
        self.t.append(time.time() - self.t0)
        return scores


class SessProc(LogitsProcessor):
    """E-0061 gsm61.py SessProc: KIVI on the attention caches after every forward call (pad positions masked)."""

    def __init__(self, sess, cache, pmask):
        self.sess, self.cache, self.pmask, self.n = sess, cache, pmask, 0

    def __call__(self, input_ids, scores):
        n_cache = self.cache.layers[self.sess.att[0]].keys.shape[-2]
        B = self.pmask.shape[0]
        valid = torch.cat([self.pmask, torch.ones(B, n_cache - self.pmask.shape[1], dtype=torch.bool,
                                                  device=self.pmask.device)], 1)
        self.sess.after_forward(self.cache, valid, record=(self.n == 0))
        self.n += 1
        return scores


def make_cache():
    if state_arm is not None:
        import arms as A
        return A.make_cache(model)
    from transformers import DynamicCache
    return DynamicCache(config=model.config)


os.makedirs(os.path.dirname(a.out), exist_ok=True)
f = open(a.out, "w")
traces, batches = {}, []
dec = lambda x: tok.decode(x, skip_special_tokens=False)
for b0 in range(0, len(probs), a.bs):
    batch = probs[b0:b0 + a.bs]
    prompts = [tok.apply_chat_template([{"role": "user", "content": q + PROMPT_SUFFIX}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=(a.mode == "think"))
               for _, q, _ in batch]
    if b0 == 0:
        info["prompt_tail_example"] = prompts[0][-80:]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    cache = make_cache()
    procs = []
    if a.cell == "kv2":
        from e61 import Sess61
        sess = Sess61(model, dict(w=16, wq=None, kv=2, state="bf16"))
        procs.append(SessProc(sess, cache, enc["attention_mask"].bool()))
    rec = SeededSampler([i for i, _, _ in batch]) if a.decoder == "sample" else GreedyRec()
    procs.append(rec)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    clock = StepClock(t0)
    procs.append(clock)
    import contextlib
    if state_arm is not None:
        import arms as A
        ctx = A.patched(state_arm)
    else:
        ctx = contextlib.nullcontext()
    with torch.no_grad(), ctx:
        out = model.generate(**enc, past_key_values=cache, max_new_tokens=a.max_new, do_sample=False,
                             pad_token_id=S.EOT, eos_token_id=S.IM_END, logits_processor=LogitsProcessorList(procs))
    torch.cuda.synchronize(); wall = time.time() - t0
    new = out[:, enc["input_ids"].shape[1]:].tolist()
    marg = torch.stack(rec.marg, 1); ent = torch.stack(rec.ent, 1); top1 = torch.stack(rec.top1, 1)
    ptok = torch.stack(rec.p_tok, 1) if a.decoder == "sample" else top1
    btok = 0
    for j, ((i, q, gold), gid) in enumerate(zip(batch, new)):
        r = score66.score(gid, gold, a.max_new, a.mode, dec)
        n = r["n_tokens"]; btok += n
        m, e, t1, pt = marg[j, :n], ent[j, :n], top1[j, :n], ptok[j, :n]
        traces[f"{i}_margin"] = m.numpy().astype(np.float16)
        traces[f"{i}_ent"] = e.numpy().astype(np.float16)
        traces[f"{i}_ptok"] = pt.numpy().astype(np.float16)
        row = {"model": a.model_tag, "cell": a.cell, "mode": a.mode, "decoder": a.decoder, "idx": i, "gold": gold,
               "max_new": a.max_new,
               **{k: r[k] for k in ("answer", "correct", "ftype", "n_tokens", "stopped", "think_closed", "think_end_pos",
                                    "n_think_end", "hit_cap", "eos_in_last_slot", "n_pad_in_body", "answer_any",
                                    "repeat_ratio", "loop")},
               "ent_mean": float(e.float().mean()), "top1_mean": float(t1.float().mean()),
               "margin_median": float(m.float().median()), "low_margin_frac": float((m < 0.5).float().mean()),
               "logp_tok_sum": float(torch.log(pt.double().clamp_min(1e-30)).sum()),
               "ids": r["ids"]}
        f.write(json.dumps(row) + "\n")
    f.flush()
    batches.append({"b0": b0, "n": len(batch), "wall_s": wall, "gen_tokens": btok, "steps": len(new[0]),
                    "prompt_len": int(enc["input_ids"].shape[1]),
                    "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2 ** 30,
                    "clock": [round(x, 3) for x in clock.t]})
    print(json.dumps({k: v for k, v in batches[-1].items() if k != "clock"}), flush=True)
    del cache, out, procs, rec
    torch.cuda.empty_cache()
np.savez_compressed(a.out.replace(".jsonl", ".traces.npz"), **traces)
if state_arm is not None and state_arm.measured:
    m = state_arm.measured
    info["state_bits_per_value"] = sum(v["bytes"] for v in m.values()) * 8 / sum(v["values"] for v in m.values())
    info["state_roundtrip_ok_all"] = all(v["roundtrip_ok"] for v in m.values())
rows = [json.loads(l) for l in open(a.out)]
info.update({"n": len(rows), "batches": batches, "wall_s": sum(b["wall_s"] for b in batches),
             "acc_at_max_new": sum(r["correct"] for r in rows) / len(rows),
             "cap_rate_at_max_new": sum(r["hit_cap"] for r in rows) / len(rows)})
json.dump(info, open(a.out.replace(".jsonl", ".info.json"), "w"))
print(json.dumps({k: v for k, v in info.items() if k not in ("batches", "ids")}, default=str)[:1500])
