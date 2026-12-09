"""E-0067 runner (from E-0064 run_eval.py): one arm over GSM8K TRAIN dev items (or HumanEval+ for the published-number
sanity check), Qwen3.5-4B, state-only rounding (W, KV, conv state BF16), thinking mode, E-0064 sampler (per-item seed
64000 + id, T 1.0 / top_p 0.95 / top_k 20) and E-0064 token-level scorer, cap --max_new_tokens (8192: the 4K cap is
read as truncation of the same ids, analysis.py).
Arms: fp, gga-rtn, gga-weyl, gga+pw-rtn, gga+pw-weyl (statecodecs.py), pace48 (E-0064 arms.pace48_int8buf)."""
import argparse, json, os, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList
from hybridquant.eval import repeat_ratio
import arms as A64
import items as I
import scorer as S
import statecodecs as C
from sampler import SeededSampler, TOPK

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
HE_PROMPT = ("Complete the following Python function. Return the complete function (with any imports it needs) in "
             "one ```python code block.\n\n```python\n{p}```")
DEV = "/SSD/actquant_rloop/work/rloop/experiments/E-0067/results/dev_ids.json"


def dev_ids():
    """100 GSM8K TRAIN ids: E-0063's 40 dev ids + 60 more train ids drawn with numpy seed 67000 (written once)."""
    if not os.path.exists(DEV):
        base = I.ids_for("train")
        rng = np.random.default_rng(67000)
        extra = [int(i) for i in rng.permutation(7473) if int(i) not in set(base)][:60]
        json.dump({"ids": base + extra, "rule": "E-0063 dev 40 + 60 train ids, numpy default_rng(67000)"},
                  open(DEV, "w"))
    return json.load(open(DEV))["ids"]


def heplus(n=None):
    import gzip
    rows = [json.loads(l) for l in gzip.open(os.environ["HEPLUS"], "rt")]
    return rows[:n] if n else rows


p = argparse.ArgumentParser()
p.add_argument("--arm", required=True, choices=C.ARMS)
p.add_argument("--model", required=True)
p.add_argument("--task", default="gsm8k", choices=["gsm8k", "heplus"])
p.add_argument("--plan", default="/SSD/actquant_rloop/work/rloop/experiments/E-0067/results/gga_plan.pt")
p.add_argument("--n", type=int, default=None)
p.add_argument("--skip", type=int, default=0)
p.add_argument("--bs", type=int, default=50)
p.add_argument("--max_new_tokens", type=int, default=8192)
p.add_argument("--out", required=True)
a = p.parse_args()

if a.task == "gsm8k":
    ids = dev_ids()[a.skip:]
    ids = ids[: a.n] if a.n else ids
    probs = I.load("train", ids)
    texts = [q + PROMPT_SUFFIX for _, q, _ in probs]
else:
    he = heplus()[a.skip:]
    he = he[: a.n] if a.n else he
    probs = [(j + a.skip, r["task_id"], None) for j, r in enumerate(he)]
    texts = [HE_PROMPT.format(p=r["prompt"]) for r in he]
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="sdpa").eval()
tok.padding_side = "left"
assert tok.pad_token_id == S.EOT and tok.eos_token_id == S.IM_END

info = {"arm": a.arm, "task": a.task, "model": a.model, "ids": [i for i, _, _ in probs], "cap": a.max_new_tokens}
method = codec = None
if a.arm == "pace48":
    from datasets import load_dataset
    wt = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"]
    calib = tok("".join(wt), return_tensors="pt").input_ids[0][: 8 * 2048].view(8, 2048)   # E-0054 / E-0064
    method, rep = A64.pace48_int8buf(model, calib)
    info["bytes"] = {"bits_per_value": rep["resident_bits_per_value"], "basis": "statequant.report formula (E-0064)"}
elif a.arm != "fp":
    method, codec = C.make_arm(a.arm, a.plan)
    info["bytes_formula"] = C.bytes_formula(codec.plan, pw_m=8 if "+pw" in a.arm else 0, weyl="weyl" in a.arm)

os.makedirs(os.path.dirname(a.out), exist_ok=True)
f = open(a.out, "w")
traces, batches = {}, []
for b0 in range(0, len(probs), a.bs):
    batch, btexts = probs[b0:b0 + a.bs], texts[b0:b0 + a.bs]
    prompts = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=True) for t in btexts]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    smp = SeededSampler([i for i, _, _ in batch])
    if codec is not None:
        codec.reset_counters()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    with torch.no_grad():
        import statequant as sq
        import contextlib
        ctx = sq.apply(model, method) if method is not None else contextlib.nullcontext()
        with ctx:
            out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, pad_token_id=S.EOT,
                                 eos_token_id=S.IM_END, logits_processor=LogitsProcessorList([smp]))
    torch.cuda.synchronize(); wall = time.time() - t0
    new = out[:, enc["input_ids"].shape[1]:].tolist()
    ent, entk, top1, marg, ptok, nk = (torch.stack(x, 1) for x in (smp.ent, smp.ent_kept, smp.top1, smp.marg, smp.p_tok, smp.n_kept))
    btok = 0
    for j, ((i, q, gold), gid) in enumerate(zip(batch, new)):
        r = S.score_ids(gid, gold if gold is not None else "0", a.max_new_tokens,
                        lambda x: tok.decode(x, skip_special_tokens=False))
        n = r["n_tokens"]; btok += n
        e, ek, t1, m, pt = ent[j, :n], entk[j, :n], top1[j, :n], marg[j, :n], ptok[j, :n]
        traces[f"{i}_margin"] = m.numpy().astype(np.float16); traces[f"{i}_ent"] = e.numpy().astype(np.float16)
        row = {"arm": a.arm, "task": a.task, "idx": i, "gold": gold,
               **{k: r[k] for k in ("answer", "correct", "ftype", "n_tokens", "stopped", "stop_token", "think_closed",
                                    "think_end_pos", "n_think_end", "hit_cap", "eos_in_last_slot", "n_pad_in_body")},
               "repeat_ratio": repeat_ratio(r["ids"]), "ent_mean": float(e.mean()), "ent_last256": float(e[-256:].mean()),
               "top1_mean": float(t1.mean()), "logp_tok_sum": float(torch.log(pt.double()).sum()),
               "margin_median": float(m.median()), "margin_mean": float(m.mean()),
               "low_margin_frac": float((m < 0.5).float().mean()), "ids": r["ids"]}
        if a.task == "heplus":
            row["task_id"] = q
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
                              "basis": "old-state codes + fp16 factors + pivots packed at store 64 (first batch); "
                                       "PW queue bytes are formula (FP8 codes + fp32 scales)"}
rows = [json.loads(l) for l in open(a.out)]
info.update({"n": len(rows), "bs": a.bs, "batches": batches, "gen_tokens": sum(b["gen_tokens"] for b in batches),
             "wall_s": sum(b["wall_s"] for b in batches), "acc": sum(r["correct"] for r in rows) / len(rows),
             "cap_rate": sum(r["hit_cap"] for r in rows) / len(rows)})
info["tok_per_s"] = info["gen_tokens"] / info["wall_s"]
json.dump(info, open(a.out.replace(".jsonl", ".info.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in info.items() if k not in ("batches", "ids")}, default=str)[:2000])
