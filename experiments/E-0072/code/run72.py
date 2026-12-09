"""E-0072 runner (E-0067 run_dev.py / E-0064 run_eval.py loop): one Arm72 over E-0067's 100 GSM8K TRAIN dev ids,
Qwen3.5-4B, thinking mode, E-0064 SeededSampler (per-item seed 64000 + id) and token-level scorer, cap 8192.
Adds a step clock (time stamp every 512 decode steps) for the throughput / 16K projection, and the arm's clip / scale
records (arms72.Arm72.summary) in <out>.info.json."""
import argparse, json, os, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList
from hybridquant.eval import repeat_ratio
import arms72 as A
import items as I
import scorer as S
from sampler import SeededSampler

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
DEV = "/SSD/actquant_rloop/work/rloop/experiments/E-0067/results/dev_ids.json"


class Clock(LogitsProcessor):
    def __init__(self, every=512):
        self.every, self.n, self.stamps = every, 0, []

    def __call__(self, input_ids, scores):
        if self.n % self.every == 0:
            torch.cuda.synchronize(); self.stamps.append((self.n, time.time()))
        self.n += 1
        return scores


p = argparse.ArgumentParser()
p.add_argument("--arm", required=True, choices=A.ARMS)
p.add_argument("--model", required=True)
p.add_argument("--anchor", default=None)
p.add_argument("--n", type=int, default=None)
p.add_argument("--bs", type=int, default=100)
p.add_argument("--max_new_tokens", type=int, default=8192)
p.add_argument("--out", required=True)
a = p.parse_args()

ids = json.load(open(DEV))["ids"]
ids = ids[: a.n] if a.n else ids
probs = I.load("train", ids)
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="sdpa").eval()
tok.padding_side = "left"
assert tok.pad_token_id == S.EOT and tok.eos_token_id == S.IM_END
anchor = torch.load(a.anchor) if a.anchor and a.arm.endswith("a") else None     # dynamic arms never read it
arm = A.Arm72(a.arm, anchor=anchor if a.arm.endswith("a") else None, measure_at=64)
info = {"arm": a.arm, "model": a.model, "ids": ids, "cap": a.max_new_tokens, "anchor": a.anchor}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
f = open(a.out, "w")
traces, batches = {}, []
for b0 in range(0, len(probs), a.bs):
    batch = probs[b0:b0 + a.bs]
    prompts = [tok.apply_chat_template([{"role": "user", "content": q + PROMPT_SUFFIX}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True) for _, q, _ in batch]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    smp = SeededSampler([i for i, _, _ in batch]); clk = Clock()
    arm.reset_counters()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    with torch.no_grad():
        cache = A.make_cache(model)
        with A.patched(arm):
            out = model.generate(**enc, past_key_values=cache, max_new_tokens=a.max_new_tokens, do_sample=False,
                                 pad_token_id=S.EOT, eos_token_id=S.IM_END,
                                 logits_processor=LogitsProcessorList([clk, smp]))
    torch.cuda.synchronize(); wall = time.time() - t0
    new = out[:, enc["input_ids"].shape[1]:].tolist()
    ent, entk, top1, marg, ptok, nk = (torch.stack(x, 1) for x in (smp.ent, smp.ent_kept, smp.top1, smp.marg, smp.p_tok, smp.n_kept))
    btok = 0
    for j, ((i, q, gold), gid) in enumerate(zip(batch, new)):
        r = S.score_ids(gid, gold, a.max_new_tokens, lambda x: tok.decode(x, skip_special_tokens=False))
        n = r["n_tokens"]; btok += n
        e, t1, m, pt = ent[j, :n], top1[j, :n], marg[j, :n], ptok[j, :n]
        traces[f"{i}_margin"] = m.numpy().astype(np.float16); traces[f"{i}_ent"] = e.numpy().astype(np.float16)
        row = {"arm": a.arm, "idx": i, "gold": gold,
               **{k: r[k] for k in ("answer", "correct", "ftype", "n_tokens", "stopped", "stop_token", "think_closed",
                                    "think_end_pos", "n_think_end", "hit_cap", "eos_in_last_slot", "n_pad_in_body")},
               "repeat_ratio": repeat_ratio(r["ids"]), "repeat_ratio_last1024": repeat_ratio(r["ids"][-1024:]),
               "ent_mean": float(e.mean()), "ent_last256": float(e[-256:].mean()),
               "top1_mean": float(t1.mean()), "logp_tok_sum": float(torch.log(pt.double()).sum()),
               "margin_median": float(m.median()), "margin_mean": float(m.mean()),
               "low_margin_frac": float((m < 0.5).float().mean()), "ids": r["ids"]}
        f.write(json.dumps(row) + "\n")
    f.flush()
    batches.append({"n": len(batch), "wall_s": wall, "gen_tokens": btok, "steps": len(new[0]),
                    "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2 ** 30,
                    "clock": [(s, t - t0) for s, t in clk.stamps]})
    print(json.dumps({k: v for k, v in batches[-1].items() if k != "clock"}), flush=True)
np.savez_compressed(a.out.replace(".jsonl", ".traces.npz"), **traces)
rows = [json.loads(l) for l in open(a.out)]
info.update(arm.summary())
info.update({"n": len(rows), "bs": a.bs, "batches": batches, "gen_tokens": sum(b["gen_tokens"] for b in batches),
             "wall_s": sum(b["wall_s"] for b in batches), "acc": sum(r["correct"] for r in rows) / len(rows),
             "cap_rate": sum(r["hit_cap"] for r in rows) / len(rows)})
info["tok_per_s"] = info["gen_tokens"] / info["wall_s"]
json.dump(info, open(a.out.replace(".jsonl", ".info.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in info.items() if k in ("arm", "n", "acc", "cap_rate", "wall_s", "tok_per_s", "measured")}, default=str))
