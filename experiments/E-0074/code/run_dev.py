"""E-0074 runner (from E-0067 run_dev.py): one arm over the 100 MATH TRAIN dev items, Qwen3.5-4B, thinking mode,
state-only rounding (W, KV, conv state BF16; the GDN recurrent state rounded at the prompt end and every decoded token),
cap --max_new_tokens 8192, one lockstep batch. --decode greedy (argmax) or sample (E-0064 per-item seeded sampler,
seed 64000 + id, T 1.0 / top_p 0.95 / top_k 20). Per item: scored row (mathscore), the generated ids, and per-step
signals (raw top1-top2 logit margin, full entropy, top-1 prob, chosen-token prob) -> <out>.jsonl, <out>.traces.npz.
Arms: bf16; U / F / S (results/plans/<arm>.pt through E-0067 GGACodec, rounding rtn, w = 1, no pivots, no queues);
gpw = E-0067 make_arm('gga+pw-rtn') = GGA@44 + PW-S8 (RTN)."""
import argparse, contextlib, json, os, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList
from hybridquant.eval import repeat_ratio
import statequant as sq
import mathitems as I
import mathscore as M
import statecodecs as C
from sampler import SeededSampler

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
ARMS = ("bf16", "U", "F", "S", "gpw")
E74 = os.environ["E74"]


class GreedyRec(LogitsProcessor):
    """Records the same per-step signals as SeededSampler and leaves the argmax (greedy) choice unchanged."""

    def __init__(self):
        self.ent, self.ent_kept, self.top1, self.marg, self.p_tok, self.n_kept = [], [], [], [], [], []

    def __call__(self, input_ids, scores):
        s = scores.float()
        lp = torch.log_softmax(s, -1); pr = lp.exp()
        self.ent.append((-(pr * lp).sum(-1)).cpu()); self.ent_kept.append(self.ent[-1])
        tv = torch.topk(s, 2, -1).values
        self.marg.append((tv[:, 0] - tv[:, 1]).cpu())
        self.top1.append(pr.max(-1).values.cpu()); self.p_tok.append(self.top1[-1])
        self.n_kept.append(torch.ones(len(s), dtype=torch.long))
        return scores


def make(arm):
    if arm == "bf16":
        return None, None
    if arm == "gpw":
        return C.make_arm("gga+pw-rtn", os.environ["GGA_PLAN"])
    codec = C.GGACodec(f"{E74}/results/plans/{arm}.pt", "rtn")
    codec.name = f"E74-{arm}-rtn"
    return codec, codec


p = argparse.ArgumentParser()
p.add_argument("--arm", required=True, choices=ARMS)
p.add_argument("--decode", required=True, choices=["greedy", "sample"])
p.add_argument("--model", default=os.environ.get("M4B"))
p.add_argument("--n", type=int, default=None)
p.add_argument("--bs", type=int, default=100)
p.add_argument("--max_new_tokens", type=int, default=8192)
p.add_argument("--out", required=True)
a = p.parse_args()

ids = I.dev_ids()
ids = ids[: a.n] if a.n else ids
probs = I.load(ids)
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="sdpa").eval()
tok.padding_side = "left"
assert tok.pad_token_id == M.EOT and tok.eos_token_id == M.IM_END
method, codec = make(a.arm)
info = {"arm": a.arm, "decode": a.decode, "model": a.model, "ids": ids, "cap": a.max_new_tokens}
if codec is not None:
    info["bytes_formula"] = C.bytes_formula(codec.plan, pw_m=8 if a.arm == "gpw" else 0)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
f = open(a.out, "w")
traces, batches = {}, []
dec = lambda x: tok.decode(x, skip_special_tokens=False)
for b0 in range(0, len(probs), a.bs):
    batch = probs[b0:b0 + a.bs]
    prompts = [tok.apply_chat_template([{"role": "user", "content": q + PROMPT_SUFFIX}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True) for _, q, _, _, _ in batch]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    rec = SeededSampler([i for i, *_ in batch]) if a.decode == "sample" else GreedyRec()
    if codec is not None:
        codec.reset_counters()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    with torch.no_grad():
        ctx = sq.apply(model, method) if method is not None else contextlib.nullcontext()
        with ctx:
            out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, pad_token_id=M.EOT,
                                 eos_token_id=M.IM_END, logits_processor=LogitsProcessorList([rec]))
    torch.cuda.synchronize(); wall = time.time() - t0
    new = out[:, enc["input_ids"].shape[1]:].tolist()
    ent, top1, marg, ptok = (torch.stack(x, 1) for x in (rec.ent, rec.top1, rec.marg, rec.p_tok))
    btok = 0
    for j, ((i, q, gold, subj, lvl), gid) in enumerate(zip(batch, new)):
        r = M.score_ids(gid, gold, a.max_new_tokens, dec)
        n = r["n_tokens"]; btok += n
        e, t1, m, pt = ent[j, :n], top1[j, :n], marg[j, :n], ptok[j, :n]
        traces[f"{i}_margin"] = m.numpy().astype(np.float16); traces[f"{i}_ent"] = e.numpy().astype(np.float16)
        traces[f"{i}_ptok"] = pt.numpy().astype(np.float16)
        te = r["think_end_pos"] if r["think_end_pos"] is not None else n
        row = {"arm": a.arm, "decode": a.decode, "idx": i, "subject": subj, "level": lvl, "gold": gold,
               **{k: r[k] for k in ("answer", "correct", "ftype", "n_tokens", "stopped", "think_closed", "think_end_pos",
                                    "n_think_end", "hit_cap", "eos_in_last_slot", "gold_boxed_in_think")},
               "repeat_ratio": repeat_ratio(r["ids"]), "ent_mean": float(e.mean()), "ent_last256": float(e[-256:].mean()),
               "top1_mean": float(t1.mean()), "logp_tok_sum": float(torch.log(pt.double().clamp_min(1e-300)).sum()),
               "margin_median": float(m.median()), "margin_mean": float(m.mean()),
               "low_margin_frac": float((m < 0.5).float().mean()),
               "think_margin_mean": float(m[:te].mean()) if te > 0 else None,
               "tail_text": dec(r["ids"][-300:]), "ids": r["ids"]}
        f.write(json.dumps(row) + "\n")
    f.flush()
    batches.append({"n": len(batch), "wall_s": wall, "gen_tokens": btok, "steps": len(new[0]),
                    "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2 ** 30})
    print(json.dumps(batches[-1]), flush=True)
np.savez_compressed(a.out.replace(".jsonl", ".traces.npz"), **traces)
if codec is not None and codec.measured:
    m = codec.measured
    info["bytes_measured"] = {"layers": len(m), "bits_per_value_state": sum(v["bytes"] for v in m.values()) * 8 /
                              sum(v["values"] for v in m.values()),
                              "roundtrip_ok_all": all(v["roundtrip_ok"] for v in m.values()),
                              "basis": "old-state codes + fp16 factors (+ pivots) packed at store 64 (first batch); "
                                       "PW queue bytes are formula"}
rows = [json.loads(l) for l in open(a.out)]
info.update({"n": len(rows), "bs": a.bs, "batches": batches, "gen_tokens": sum(b["gen_tokens"] for b in batches),
             "wall_s": sum(b["wall_s"] for b in batches), "acc": sum(r["correct"] for r in rows) / len(rows),
             "cap_rate": sum(r["hit_cap"] for r in rows) / len(rows),
             "cap_open_think_rate": sum(r["ftype"] == "cap_open_think" for r in rows) / len(rows)})
info["tok_per_s"] = info["gen_tokens"] / info["wall_s"]
json.dump(info, open(a.out.replace(".jsonl", ".info.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in info.items() if k not in ("batches", "ids")}, default=str)[:2000])
