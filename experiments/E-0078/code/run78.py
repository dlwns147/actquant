"""E-0078 runner: one arm (kv4 | kv2 | prog), W4 + PACE48 (E-0068 a4 settings), thinking sampled, cap 16384, batches of
--bs in fixed order. One file per batch (resumable): <out>/<arm>_b<k>.jsonl / .traces.npz / .info.json."""
import argparse, json, os, time
import numpy as np, torch
from transformers import LogitsProcessorList
import arms68 as R, items78, mathscore as M
from e61 import Sess61
from hybridquant.eval import repeat_ratio
from kv78 import KVProc
from sampler import SeededSampler
SUF = "\nPlease reason step by step, and put your final answer within \\boxed{}."
p = argparse.ArgumentParser()
p.add_argument("--arm", required=True, choices=["kv4", "kv2", "prog"])
p.add_argument("--bs", type=int, default=60)
p.add_argument("--cap", type=int, default=16384)
p.add_argument("--ts", type=int, default=8192)
p.add_argument("--smoke", action="store_true")
p.add_argument("--out", required=True)
a = p.parse_args()
assert a.smoke or (a.cap, a.ts) == (16384, 8192)
torch.cuda.set_per_process_memory_fraction(0.9)
items = items78.load(a.smoke)
os.makedirs(a.out, exist_ok=True)
model, tok = R.load_model(os.environ["M4B"])
tok.padding_side = "left"
assert tok.pad_token_id == M.EOT and tok.eos_token_id == M.IM_END
ws, winfo = R.set_weights(model, "awqgptq4")
pace, pinfo = R.calibrate_pace(model, tok)
rt = R.ArmRuntime(model, "a4", pace)
dec = lambda x: tok.decode(x, skip_special_tokens=False)
for k, b0 in enumerate(range(0, len(items), a.bs)):
    base = os.path.join(a.out, f"{a.arm}_b{k}")
    if os.path.exists(base + ".info.json"):
        continue
    batch = items[b0:b0 + a.bs]
    prompts = [tok.apply_chat_template([{"role": "user", "content": q + SUF}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=True) for _, q, *_ in batch]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    cache = rt.make_cache()
    sess = Sess61(model, dict(w=4, wq=None, kv=2 if a.arm == "kv2" else 4, state="fp"))   # state = PACE in rt.context()
    proc = KVProc(sess, cache, enc["attention_mask"].bool(), a.ts, a.cap, a.arm == "prog")
    rec = SeededSampler([i for i, *_ in batch])
    torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    with torch.no_grad(), rt.context():
        out = model.generate(**enc, past_key_values=cache, max_new_tokens=a.cap, do_sample=False, pad_token_id=M.EOT,
                             eos_token_id=M.IM_END, logits_processor=LogitsProcessorList([proc, rec]))
    torch.cuda.synchronize(); wall = time.time() - t0
    new = out[:, enc["input_ids"].shape[1]:].tolist()
    ent, top1, marg, ptok = (torch.stack(x, 1) for x in (rec.ent, rec.top1, rec.marg, rec.p_tok))
    traces = {}
    with open(base + ".jsonl", "w") as f:
        for j, ((i, q, gold, subj, lvl), gid) in enumerate(zip(batch, new)):
            r = M.score_ids(gid, gold, a.cap, dec)
            n = r["n_tokens"]; m, e, t1, pt = marg[j, :n], ent[j, :n], top1[j, :n], ptok[j, :n]
            for nm, v in (("margin", m), ("ent", e), ("ptok", pt)):
                traces[f"{i}_{nm}"] = v.numpy().astype(np.float16)
            rr = repeat_ratio(r["ids"])
            f.write(json.dumps({"arm": a.arm, "idx": i, "subject": subj, "level": lvl, "gold": gold, "batch": k,
                **{x: r[x] for x in ("answer", "correct", "ftype", "n_tokens", "stopped", "think_closed", "think_end_pos",
                                     "hit_cap", "eos_in_last_slot", "gold_boxed_in_think")},
                "repeat_ratio": rr, "loop": rr > 0.5,
                "ent_mean": float(e.mean()), "top1_mean": float(t1.mean()), "margin_median": float(m.median()),
                "low_margin_frac": float((m < 0.5).float().mean()),
                "margin_median_post_ts": float(m[a.ts:].median()) if n > a.ts else None,
                "ent_mean_post_ts": float(e[a.ts:].mean()) if n > a.ts else None,
                "logp_tok_sum": float(torch.log(pt.double().clamp_min(1e-300)).sum()),
                "tail_text": dec(r["ids"][-200:]), "ids": r["ids"]}) + "\n")
    np.savez_compressed(base + ".traces.npz", **traces)
    info = dict(arm=a.arm, batch=k, bs=len(batch), cap=a.cap, ts=a.ts, wall_s=wall, steps=len(new[0]), kv_bytes=proc.bytes,
                prompt_lens=enc["attention_mask"].sum(1).tolist(), peak_mem_GiB=torch.cuda.max_memory_allocated() / 2 ** 30,
                weights=winfo, pace=pinfo, n_att=len(sess.att))
    json.dump(info, open(base + ".info.json", "w"), default=str)
    print(json.dumps({x: info[x] for x in ("arm", "batch", "wall_s", "steps", "kv_bytes", "peak_mem_GiB")}), flush=True)
    del cache, out, proc, rec, sess
    torch.cuda.empty_cache()
