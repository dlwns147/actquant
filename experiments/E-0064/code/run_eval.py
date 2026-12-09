"""E-0064 production runner: one model x one arm over a list of GSM8K items, state-only rounding (W, KV BF16; conv state
BF16; GDN recurrent state rounded at every store, ingestion + decode), thinking mode, 4096-token cap.

Sampler (prereg rev 4; exec_2 fix 4): sampler.SeededSampler = the reference HF warpers (top_k 20 with ties at the 20th
logit kept, top_p 0.95, min_p 0, temperature 1.0) called as generate() calls them, then one float64 uniform per step from
item i's own CPU torch.Generator (seed SEED_BASE + i) mapped by the inverse CDF in token-id order. The token is forced
through generate()'s greedy step (all other logits -inf). Two arms on the same item sample the same token at step k
whenever their processed distributions agree closely enough; a row's draws never depend on the other rows of its batch. Batches are
the fixed item order cut into blocks of --bs (identical for every arm).

Scoring: scorer.score_ids on token ids through the stop event. Per item it records the generated ids (through the stop
token), counts, failure type, parsed answer, and per-step signals of the processed distribution (entropy of the tempered
full-vocab distribution, top-1 probability and entropy after top-k/top-p, raw top1-top2 logit margin, the sampled
token's probability), summarised per item; the full per-step margin / entropy traces go to a .npz next to the rows.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList
from hybridquant.eval import repeat_ratio
import arms as A
import items as I
import scorer as S
from sampler import SeededSampler, SEED_BASE, TEMP, TOPK, TOPP, MINP

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
p = argparse.ArgumentParser()
p.add_argument("--arm", required=True, choices=[a for a in A.ARMS if a != "weyl644"])
p.add_argument("--model", required=True)
p.add_argument("--model_tag", required=True, choices=["4B", "2B"])
p.add_argument("--split", required=True, choices=["train", "test"])
p.add_argument("--n", type=int, default=None, help="first n ids of the list (smoke)")
p.add_argument("--bs", type=int, default=40)
p.add_argument("--max_new_tokens", type=int, default=4096)
p.add_argument("--out", required=True)
a = p.parse_args()

ids = I.ids_for(a.split)
if a.split == "test":
    assert len(ids) == 300 and len(set(ids)) == 300 and a.n is None, "verdict run must cover exactly the 300 draw ids"
ids = ids[: a.n] if a.n else ids
probs = I.load(a.split, ids)
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
tok.padding_side = "left"
assert tok.pad_token_id == S.EOT and tok.eos_token_id == S.IM_END
assert tok.convert_tokens_to_ids("</think>") == S.THINK_END


info = {"arm": a.arm, "model": a.model, "model_tag": a.model_tag, "split": a.split, "ids": ids,
        "sampler": {"temperature": TEMP, "top_k": TOPK, "top_p": TOPP, "min_p": MINP, "seed": f"{SEED_BASE} + item idx",
                    "draw": "HF reference warpers + 1 uniform/step inverse CDF (token-id order)"},
        "stop": {"eos_token_id": S.IM_END, "pad_token_id": S.EOT, "credit": "EOS before slot cap"}}
arm = pace = None
if a.arm == "pace48":
    from datasets import load_dataset
    wt = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"]
    calib = tok("".join(wt), return_tensors="pt").input_ids[0][: 8 * 2048].view(8, 2048)  # E-0054 calibration
    pace, rep = A.pace48_int8buf(model, calib)
    info["pace_report"] = {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in rep.items()}
    info["pace_hi_heads"] = {int(k): torch.nonzero(m).view(-1).tolist() for k, m in pace.masks.items()}
else:
    arm = A.StateArm(a.arm, measure_at=64)

os.makedirs(os.path.dirname(a.out), exist_ok=True)
f = open(a.out, "w")
traces = {}
tot_tok, tot_wall, batches = 0, 0.0, []
for b0 in range(0, len(probs), a.bs):
    batch = probs[b0:b0 + a.bs]
    prompts = [tok.apply_chat_template([{"role": "user", "content": q + PROMPT_SUFFIX}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True) for _, q, _ in batch]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    smp = SeededSampler([i for i, _, _ in batch])
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    with torch.no_grad():
        cache = A.make_cache(model)
        if pace is not None:
            import statequant as sq
            ctx = sq.apply(model, pace)
        else:
            ctx = A.patched(arm)
        with ctx:
            out = model.generate(**enc, past_key_values=cache, max_new_tokens=a.max_new_tokens, do_sample=False,
                                 pad_token_id=S.EOT, eos_token_id=S.IM_END,
                                 logits_processor=LogitsProcessorList([smp]))
    torch.cuda.synchronize(); wall = time.time() - t0
    new = out[:, enc["input_ids"].shape[1]:].tolist()
    ent, entk, top1, marg, ptok, nk = (torch.stack(x, 1) for x in (smp.ent, smp.ent_kept, smp.top1, smp.marg, smp.p_tok, smp.n_kept))
    btok = 0
    for j, ((i, q, gold), gid) in enumerate(zip(batch, new)):
        r = S.score_ids(gid, gold, a.max_new_tokens, lambda x: tok.decode(x, skip_special_tokens=False))
        n = r["n_tokens"]; btok += n
        e, ek, t1, m, pt, kk = ent[j, :n], entk[j, :n], top1[j, :n], marg[j, :n], ptok[j, :n], nk[j, :n]
        traces[f"{i}_margin"] = m.numpy().astype(np.float16); traces[f"{i}_ent"] = e.numpy().astype(np.float16)
        row = {"model": a.model_tag, "arm": a.arm, "idx": i, "split": a.split, "gold": gold,
               **{k: r[k] for k in ("answer", "correct", "ftype", "n_tokens", "stopped", "stop_token", "think_closed",
                                    "think_end_pos", "n_think_end", "hit_cap", "eos_in_last_slot", "n_pad_in_body",
                                    "answer_any")},
               "n_kept_mean": float(kk.float().mean()), "n_kept_max": int(kk.max()), "steps_kept_gt_topk": int((kk > TOPK).sum()),
               "repeat_ratio": repeat_ratio(r["ids"]), "ent_mean": float(e.mean()), "ent_last256": float(e[-256:].mean()),
               "ent_kept_mean": float(ek.mean()), "top1_mean": float(t1.mean()), "p_tok_mean": float(pt.mean()),
               "logp_tok_sum": float(torch.log(pt.double()).sum()), "margin_median": float(m.median()),
               "margin_mean": float(m.mean()), "low_margin_frac": float((m < 0.5).float().mean()),
               "ids": r["ids"]}
        f.write(json.dumps(row) + "\n")
    f.flush()
    tot_tok += btok; tot_wall += wall
    batches.append({"n": len(batch), "wall_s": wall, "gen_tokens": btok, "steps": len(new[0]),
                    "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2 ** 30})
    print(json.dumps(batches[-1]), flush=True)
np.savez_compressed(a.out.replace(".jsonl", ".traces.npz"), **traces)

if arm is not None and arm.measured:
    m = arm.measured
    info["measured"] = {"layers": len(m), "bytes_total_all_layers": sum(v["bytes"] for v in m.values()),
                        "values_total": sum(v["values"] for v in m.values()),
                        "bits_per_value": sum(v["bytes"] for v in m.values()) * 8 / sum(v["values"] for v in m.values()),
                        "bytes_per_seq": sum(v["bytes"] for v in m.values()) / next(iter(m.values()))["batch"],
                        "roundtrip_ok_all": all(v["roundtrip_ok"] for v in m.values()),
                        "basis": "packed tensors nbytes (measured at store 64, first batch)"}
if pace is not None:
    r = info["pace_report"]
    info["measured"] = {"bits_per_value": r["resident_bits_per_value"], "bytes_per_seq": r["state_MiB_per_seq"] * 2 ** 20,
                        "basis": "statequant.report formula over the calibrated masks"}
rows = [json.loads(l) for l in open(a.out)]
info.update({"n": len(rows), "bs": a.bs, "batches": batches, "gen_tokens": tot_tok, "wall_s": tot_wall,
             "tok_per_s": tot_tok / tot_wall, "acc": sum(r["correct"] for r in rows) / len(rows),
             "cap_rate": sum(r["hit_cap"] for r in rows) / len(rows)})
json.dump(info, open(a.out.replace(".jsonl", ".info.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in info.items() if k not in ("batches", "ids", "pace_hi_heads")}, default=str)[:2000])
