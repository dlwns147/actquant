"""E-0081 copy of E-0068 gsm68.py (imports arms76; R.use(arm)). E-0068 GSM8K runner (endpoints 1-2): one arm, several (mode, decoder, cap) runs over the fixed item list.
Built from E-0066 run66.py (prompt, chat template, sampler, signals, scorer) with the E-0068 arms (arms68.py).

  nothink:greedy:1024   enable_thinking False, argmax, 1K cap
  nothink:sample:1024   enable_thinking False, E-0064 SeededSampler (T 1.0, top_p 0.95, top_k 20, seed 64000 + item id)
  think:sample:16384    enable_thinking True, same sampler, 16K cap
Scoring: score66.score (E-0064 token-level scorer: EOS strictly before the cap slot, last number after </think>;
nothink prepends a virtual </think>). Per item: the generated ids through the stop, failure type, tokens, </think>
position, 8-gram repeat ratio / loop flag, per-step signal summaries (raw top1-top2 logit margin, full-vocab entropy,
top-1 prob, probability of the emitted token); full per-step traces in <run>.traces.npz. Same items, batches (fixed
order cut into --bs blocks) and per-item sampler seeds for every arm. Resumable: a batch whose items are all in the
rows file is skipped."""
import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import LogitsProcessor, LogitsProcessorList

import arms95 as R
import items68
import score66
import scorer as S
from sampler import MINP, SEED_BASE, TEMP, TOPK, TOPP, SeededSampler

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
p = argparse.ArgumentParser()
p.add_argument("--arm", required=True, choices=["bf16", "awqonly", "awqclipstd"])
p.add_argument("--first", type=int, default=None, help="pilot: only the first N items")
p.add_argument("--runs", required=True, help="comma list of mode:decoder:cap")
p.add_argument("--bs", type=int, default=50)
p.add_argument("--bs_nothink", type=int, default=100)
p.add_argument("--smoke", action="store_true", help="the 2 smoke (train) items instead of the 300 test items")
p.add_argument("--max_new_override", type=int, default=None, help="smoke only: shorter cap for think runs")
p.add_argument("--bidx", default=None, help="comma list of batch indices (b0 // bs) to run; default all")
p.add_argument("--out", required=True)
a = p.parse_args()
assert a.max_new_override is None or a.smoke
R.use(a.arm)
MK = os.environ["MK"]
split, ids = items68.ids(smoke=a.smoke)
probs = items68.load(split, ids)
if a.first:
    probs = probs[:a.first]
    ids = [x[0] for x in probs]
R.cap_memory()
model, tok = R.load_model(os.environ["MPATH"])
tok.padding_side = "left"
assert tok.pad_token_id == S.EOT and tok.eos_token_id == S.IM_END
assert tok.convert_tokens_to_ids("</think>") == S.THINK_END
ws, winfo = R.set_weights(model, R.wkey(a.arm))
pace, pinfo = (R.calibrate_pace(model, tok) if R.ARMS[a.arm]["state"] == "pace48" else (None, {}))
rt = R.ArmRuntime(model, a.arm, pace)
os.makedirs(a.out, exist_ok=True)


class GreedyRec(LogitsProcessor):
    """E-0066 GreedyRec: per-step entropy, top-1 prob, raw top1-top2 margin under argmax decoding."""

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


sel = None if a.bidx is None else {int(x) for x in a.bidx.split(',')}
dec = lambda x: tok.decode(x, skip_special_tokens=False)  # noqa: E731
for run in a.runs.split(","):
    mode, decoder, cap = run.split(":")
    cap = int(cap)
    if a.max_new_override and mode == "think":
        cap = a.max_new_override
    bs = a.bs if mode == "think" else a.bs_nothink
    tag = f"{a.arm}_{mode}_{decoder}"
    fn = os.path.join(a.out, tag + ".jsonl")
    done = set()
    if os.path.exists(fn):
        done = {json.loads(l)["idx"] for l in open(fn) if l.strip()}
    info = {"arm": a.arm, "model_key": MK, "desc": R.DESC[a.arm], "arm_spec": R.ARMS[a.arm], "mode": mode, "decoder": decoder,
            "max_new": cap, "bs": bs, "split": split, "ids": ids, "weights": winfo, **pinfo,
            "sampler": {"temperature": TEMP, "top_k": TOPK, "top_p": TOPP, "min_p": MINP, "seed": f"{SEED_BASE} + item idx"}
            if decoder == "sample" else "greedy argmax", "mem_cap_gib": os.environ.get("E68_MEM_GIB")}
    f = open(fn, "a")
    traces = dict(np.load(fn.replace(".jsonl", ".traces.npz"))) if os.path.exists(
        fn.replace(".jsonl", ".traces.npz")) else {}
    batches = []
    for b0 in range(0, len(probs), bs):
        batch = probs[b0:b0 + bs]
        if sel is not None and b0 // bs not in sel:
            continue
        if all(i in done for i, _, _ in batch):
            continue
        prompts = [tok.apply_chat_template([{"role": "user", "content": q + PROMPT_SUFFIX}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=(mode == "think"))
                   for _, q, _ in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        cache, procs, ctx, sess = rt.begin(enc["attention_mask"].bool())
        rec = SeededSampler([i for i, _, _ in batch]) if decoder == "sample" else GreedyRec()
        procs = procs + [rec]
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        with torch.no_grad(), ctx:
            out = model.generate(**enc, past_key_values=cache, max_new_tokens=cap, do_sample=False,
                                 pad_token_id=S.EOT, eos_token_id=S.IM_END, logits_processor=LogitsProcessorList(procs))
        torch.cuda.synchronize(); wall = time.time() - t0
        new = out[:, enc["input_ids"].shape[1]:].tolist()
        marg = torch.stack(rec.marg, 1); ent = torch.stack(rec.ent, 1); top1 = torch.stack(rec.top1, 1)
        ptok = torch.stack(rec.p_tok, 1) if decoder == "sample" else top1
        btok = 0
        for j, ((i, q, gold), gid) in enumerate(zip(batch, new)):
            r = score66.score(gid, gold, cap, mode, dec)
            n = r["n_tokens"]; btok += n
            m, e, t1, pt = marg[j, :n], ent[j, :n], top1[j, :n], ptok[j, :n]
            for k, v in (("margin", m), ("ent", e), ("ptok", pt)):
                traces[f"{i}_{k}"] = v.numpy().astype(np.float16)
            row = {"arm": a.arm, "model_key": MK, "mode": mode, "decoder": decoder, "idx": i, "split": split, "gold": gold, "max_new": cap,
                   **{k: r[k] for k in ("answer", "correct", "ftype", "n_tokens", "stopped", "think_closed",
                                        "think_end_pos", "n_think_end", "hit_cap", "eos_in_last_slot", "n_pad_in_body",
                                        "answer_any", "repeat_ratio", "loop")},
                   "ent_mean": float(e.float().mean()), "top1_mean": float(t1.float().mean()),
                   "margin_median": float(m.float().median()), "low_margin_frac": float((m < 0.5).float().mean()),
                   "logp_tok_sum": float(torch.log(pt.double().clamp_min(1e-30)).sum()),
                   "ids": r["ids"]}
            f.write(json.dumps(row) + "\n")
        f.flush()
        st = {}
        if sess is not None and sess.stats["state_relerr"]:
            v = sess.stats["state_relerr"]
            st["state_relerr_prefill_mean"] = sum(v.values()) / len(v)
        if rt.last_stats is not None:
            st["hq"] = rt.last_stats.summary()
            if rt.last_stats.last_state_rel_err:
                v = rt.last_stats.last_state_rel_err
                st["hq_state_relerr_last_mean"] = sum(v.values()) / len(v)
        batches.append({"b0": b0, "n": len(batch), "wall_s": wall, "gen_tokens": btok, "steps": len(new[0]),
                        "prompt_len": int(enc["input_ids"].shape[1]),
                        "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2 ** 30, **st})
        print(json.dumps(batches[-1]), flush=True)
        np.savez_compressed(fn.replace(".jsonl", ".traces.npz"), **traces)
        if "dtypes" not in info:
            dts = {}
            for ly in cache.layers:
                for k, v in list(vars(ly).items()) + [(n, getattr(ly, n, None)) for n in ("conv_states", "recurrent_states")]:
                    if torch.is_tensor(v):
                        dts.setdefault(k, set()).add(str(v.dtype))
                    elif k in ("conv_states", "recurrent_states"):
                        if isinstance(v, dict):
                            for kk, vv in v.items():
                                dts.setdefault(k, set()).add(str(vv.dtype) if torch.is_tensor(vv) else f"{type(vv).__name__}")
                        else:
                            dts.setdefault(k, set()).add(f"non-tensor:{type(v).__name__}")
            info["dtypes"] = {"cache_tensors": {k: sorted(v) for k, v in dts.items()},
                              "weights_param": sorted({str(q.dtype) for q in model.parameters()}), "model_key": MK}
            print("DTYPES", json.dumps(info["dtypes"]), flush=True)
        del cache, out, procs, rec, sess
        torch.cuda.empty_cache()
    f.close()
    rows = [json.loads(l) for l in open(fn)]
    info.update({"n": len(rows), "batches": batches, "wall_s": sum(b["wall_s"] for b in batches),
                 "acc": sum(r["correct"] for r in rows) / max(1, len(rows)),
                 "cap_rate": sum(r["hit_cap"] for r in rows) / max(1, len(rows))})
    old = fn.replace(".jsonl", ".info.json")
    if os.path.exists(old):  # resumed: keep earlier batch records
        prev = json.load(open(old))
        info["batches"] = prev.get("batches", []) + batches
        info["wall_s"] = sum(b["wall_s"] for b in info["batches"])
    json.dump(info, open(old, "w"))
    print(json.dumps({k: v for k, v in info.items() if k not in ("batches", "ids", "pace_hi_heads")}, default=str)[:1500],
          flush=True)
