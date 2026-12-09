"""E-0063 item 3/4: one arm on the GSM8K-train dev items, Qwen3.5-4B, state-only rounding (W, KV BF16), thinking mode,
4096-token cap, E-0054's prompt / sampling / answer rule (hybridquant run_gsm8k.py). One jsonl row per item with
answer, correctness, token count, cap hit, failure type, per-step signals (entropy, top-1 probability, top1-top2
logit margin of the processed distribution) summarised, plus the arm's measured bytes and wall-clock throughput.
"""
import argparse, base64, json, os, sys, time, zlib
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList
from hybridquant.eval import extract_answer, normalize_answer, repeat_ratio
import arms as A

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
p = argparse.ArgumentParser()
p.add_argument("--arm", required=True, choices=A.ARMS)
p.add_argument("--model", required=True)
p.add_argument("--dev", required=True, help="dev_ids.json")
p.add_argument("--n", type=int, default=40)
p.add_argument("--bs", type=int, default=40)
p.add_argument("--max_new_tokens", type=int, default=4096)
p.add_argument("--stats", default=None, help="state_stats.json (hi_heads for weyl644)")
p.add_argument("--pace_bits", type=float, default=None)
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

from datasets import load_dataset
ds = load_dataset("openai/gsm8k", "main", split="train")
dev = json.load(open(a.dev))["ids"][: a.n]
probs = [(i, ds[i]["question"], normalize_answer(ds[i]["answer"].split("####")[-1])) for i in dev]
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token


class Sig(LogitsProcessor):
    def __init__(self):
        self.ent, self.top1, self.marg = [], [], []

    def __call__(self, input_ids, scores):
        s = scores.float()
        fin = torch.isfinite(s)
        lp = torch.log_softmax(torch.where(fin, s, torch.full_like(s, -1e30)), -1)
        pr = lp.exp()
        self.ent.append((-(pr * torch.where(fin, lp, torch.zeros_like(lp))).sum(-1)).cpu())
        t2 = torch.topk(s, 2, -1).values
        self.top1.append(pr.max(-1).values.cpu())
        self.marg.append((t2[:, 0] - t2[:, 1]).cpu())
        return scores


info = {"arm": a.arm}
arm = None
pace = None
if a.arm == "pace48":
    from datasets import load_dataset as L2
    wt = L2("wikitext", "wikitext-2-raw-v1", split="test")["text"]
    calib = tok("".join(wt), return_tensors="pt").input_ids[0][: 8 * 2048].view(8, 2048)  # E-0054 calibration
    pace, rep = A.pace48_int8buf(model, calib)
    info["pace_report"] = {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in rep.items()}
    info["pace_hi_heads"] = {int(k): torch.nonzero(m).view(-1).tolist() for k, m in pace.masks.items()}
else:
    hi = {}
    if a.arm == "weyl644":
        st = json.load(open(a.stats))
        target = a.pace_bits
        # 6-bit rows cost 6 + 48/128 bits, 7-bit rows 7 + 48/128 bits: n_hi heads of 32 per layer at 7 bit
        n_hi = round((target - 6.375) * 32)
        info["weyl644_target_bits"] = target; info["weyl644_n_hi_per_layer"] = n_hi
        hi = {int(li): h[:n_hi] for li, h in st["hi_heads_full"].items()} if "hi_heads_full" in st else \
             {int(li): h[:n_hi] for li, h in st["hi_heads"].items()}
        info["weyl644_hi_heads"] = hi
    arm = A.StateArm(a.arm, hi_heads=hi, measure_at=64)

os.makedirs(os.path.dirname(a.out), exist_ok=True)
f = open(a.out, "w")
tot_tok, tot_wall, batches = 0, 0.0, []
for b0 in range(0, len(probs), a.bs):
    batch = probs[b0:b0 + a.bs]
    prompts = [tok.apply_chat_template([{"role": "user", "content": q + PROMPT_SUFFIX}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True) for _, q, _ in batch]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    torch.manual_seed(a.seed * 1_000_003 + batch[0][0])
    sig = Sig()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    with torch.no_grad():
        cache = A.make_cache(model)
        if pace is not None:
            import statequant as sq
            ctx = sq.apply(model, pace)
        else:
            ctx = A.patched(arm)
        with ctx:
            out = model.generate(**enc, past_key_values=cache, max_new_tokens=a.max_new_tokens, do_sample=True,
                                 temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, pad_token_id=tok.pad_token_id,
                                 logits_processor=LogitsProcessorList([sig]))
    torch.cuda.synchronize(); wall = time.time() - t0
    new = out[:, enc["input_ids"].shape[1]:].tolist()
    ent = torch.stack(sig.ent, 1); top1 = torch.stack(sig.top1, 1); marg = torch.stack(sig.marg, 1)
    btok = 0
    for j, ((i, q, gold), ids) in enumerate(zip(batch, new)):
        if tok.pad_token_id != tok.eos_token_id and tok.pad_token_id in ids:
            ids = ids[:ids.index(tok.pad_token_id)]
        else:  # pad == eos: cut after the first eos
            if tok.eos_token_id in ids:
                ids = ids[:ids.index(tok.eos_token_id) + 1]
        n = len(ids); btok += n
        text = tok.decode(ids, skip_special_tokens=True)
        ans = extract_answer(text)
        ok = normalize_answer(ans) == gold
        cap = n >= a.max_new_tokens
        closed = "</think>" in text
        ftype = ("correct" if ok and not cap else "correct_but_capped" if ok else
                 "capped_open_think" if cap and not closed else "capped_after_think" if cap else
                 "no_answer" if ans is None else "wrong_number")
        e, t1, m = ent[j, :n], top1[j, :n], marg[j, :n]
        row = {"arm": a.arm, "idx": i, "split": "train", "gold": gold, "answer": ans, "correct_stored": bool(ok),
               "correct": bool(ok and not cap), "n_tokens": n, "hit_budget": cap, "think_closed": closed, "ftype": ftype,
               "repeat_ratio": repeat_ratio(ids), "ent_mean": float(e.mean()), "ent_last256": float(e[-256:].mean()),
               "top1_mean": float(t1.mean()), "margin_median": float(m.median()),
               "low_margin_frac": float((m < 0.5).float().mean()),
               "text_zlib_b64": base64.b64encode(zlib.compress(text.encode())).decode()}
        f.write(json.dumps(row) + "\n")
    f.flush()
    tot_tok += btok; tot_wall += wall
    batches.append({"n": len(batch), "wall_s": wall, "gen_tokens": btok, "steps": len(new[0]),
                    "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2 ** 30})
    print(json.dumps(batches[-1]), flush=True)

if arm is not None and arm.measured:
    m = arm.measured
    info["measured"] = {"layers": len(m), "bytes_total_all_layers": sum(v["bytes"] for v in m.values()),
                        "values_total": sum(v["values"] for v in m.values()),
                        "bits_per_value": sum(v["bytes"] for v in m.values()) * 8 / sum(v["values"] for v in m.values()),
                        "bytes_per_seq": sum(v["bytes"] for v in m.values()) / next(iter(m.values()))["batch"],
                        "roundtrip_ok_all": all(v["roundtrip_ok"] for v in m.values()),
                        "per_layer_bits": {k: v["bits_per_value"] for k, v in m.items()}, "basis": "packed tensors nbytes"}
if pace is not None:
    r = info["pace_report"]
    info["measured"] = {"bits_per_value": r["resident_bits_per_value"], "payload_bits": r["payload_bits_per_value"],
                        "buffer_bits": r["buffer_bits_per_value"], "bytes_per_seq": r["state_MiB_per_seq"] * 2 ** 20,
                        "basis": "statequant.report formula over the calibrated masks (fake-quant reference path holds "
                                 "no packed container)"}
info.update({"n": len(probs), "bs": a.bs, "batches": batches, "gen_tokens": tot_tok, "wall_s": tot_wall,
             "tok_per_s": tot_tok / tot_wall, "gpu_h_per_item": tot_wall / 3600 / len(probs),
             "gpu_h_300_items": 300 * tot_wall / 3600 / len(probs), "acc": None})
rows = [json.loads(l) for l in open(a.out)]
info["acc"] = sum(r["correct"] for r in rows) / len(rows)
info["acc_stored"] = sum(r["correct_stored"] for r in rows) / len(rows)
info["cap_rate"] = sum(r["hit_budget"] for r in rows) / len(rows)
json.dump(info, open(a.out.replace(".jsonl", ".info.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in info.items() if k not in ("batches",)}, default=str)[:3000])
