"""E-0065 dev runner: Qwen3.5-2B (BF16 weights, native GDN state), one KV arm x one decoder over GSM8K TRAIN dev ids.

Protocol = E-0064's (code imported read-only from experiments/E-0064/code): chat template, thinking mode, suffix
'Please reason step by step, and put your final answer within \\boxed{}.', left padding, model.generate, 4,096-token cap,
EOS <|im_end|> only; scorer.score_ids (token-level completion scorer). Decoders: `sampled` = sampler.SeededSampler
(HF reference warpers T 1.0 / top-k 20 / top-p 0.95, per-item seed 64000 + idx); `greedy` = GreedyRec (argmax of the raw
logits, same per-step signals). The KV session (kv65.Sess65) runs as the FIRST logits processor, i.e. after every forward
call (E-0061's placement), then the decoder processor.
Rows -> --out (jsonl, one per item: ids, counts, ftype, answer, per-item signal summaries); per-step margin / entropy
traces -> .traces.npz; run info (throughput, peak memory) -> .info.json.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, "/SSD/actquant_rloop/work/rloop/experiments/E-0064/code")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, LogitsProcessor, LogitsProcessorList  # noqa
from hybridquant.eval import repeat_ratio  # noqa: E402
import scorer as S  # noqa: E402  (E-0064)
from sampler import SeededSampler, TOPK  # noqa: E402  (E-0064)
import kv65  # noqa: E402

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
MODEL = "/SSD/huggingface/Qwen/Qwen3.5-2B"
DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "dev_ids.json")


class GreedyRec(LogitsProcessor):
    """Same signal recording as SeededSampler; token = argmax of the raw logits (forced through greedy)."""

    def __init__(self, n):
        self.ent, self.ent_kept, self.top1, self.marg, self.p_tok, self.n_kept = [], [], [], [], [], []

    def __call__(self, input_ids, scores):
        s = scores.float()
        lp = torch.log_softmax(s, -1)
        self.ent.append((-(lp.exp() * lp).sum(-1)).cpu())
        tv = torch.topk(s, 2, -1).values
        self.marg.append((tv[:, 0] - tv[:, 1]).cpu())
        j = s.argmax(-1)
        p = lp.exp()
        self.top1.append(p.max(-1).values.cpu())
        self.ent_kept.append(self.ent[-1])
        self.n_kept.append(torch.ones_like(j).cpu())
        self.p_tok.append(p.gather(1, j[:, None])[:, 0].cpu())
        out = torch.full_like(scores, -float("inf"))
        out.scatter_(1, j[:, None], 0.0)
        return out


class KVProc(LogitsProcessor):
    def __init__(self, sess, cache, pmask):
        self.sess, self.cache, self.pmask = sess, cache, pmask

    def __call__(self, input_ids, scores):
        n_cache = self.cache.layers[self.sess.att[0]].keys.shape[-2]
        B = self.pmask.shape[0]
        valid = torch.cat([self.pmask, torch.ones(B, n_cache - self.pmask.shape[1], dtype=torch.bool,
                                                  device=self.pmask.device)], 1)
        self.sess.after_forward(self.cache, valid)
        return scores


def load_items(ids):
    from datasets import load_dataset
    from hybridquant.eval import normalize_answer
    ds = load_dataset("openai/gsm8k", "main", split="train")
    return [(int(i), ds[int(i)]["question"], normalize_answer(ds[int(i)]["answer"].split("####")[-1])) for i in ids]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=kv65.ARMS)
    p.add_argument("--decoder", required=True, choices=["greedy", "sampled"])
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--bs", type=int, default=100)
    p.add_argument("--max_new_tokens", type=int, default=4096)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ids = json.load(open(DEV))["ids"]
    ids = ids[: a.n] if a.n else ids
    probs = load_items(ids)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa").eval()
    kv65.install()
    tok.padding_side = "left"
    assert tok.pad_token_id == S.EOT and tok.eos_token_id == S.IM_END
    tc = getattr(model.config, "text_config", model.config)
    att = [i for i, t in enumerate(tc.layer_types) if t == "full_attention"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    f = open(a.out, "w")
    traces, batches = {}, []
    for b0 in range(0, len(probs), a.bs):
        batch = probs[b0:b0 + a.bs]
        prompts = [tok.apply_chat_template([{"role": "user", "content": q + PROMPT_SUFFIX}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=True) for _, q, _ in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        dec = SeededSampler([i for i, _, _ in batch]) if a.decoder == "sampled" else GreedyRec(len(batch))
        cache = DynamicCache(config=model.config)
        sess = kv65.Sess65(a.arm, att)
        kv65.CURRENT["sess"] = sess
        kvp = KVProc(sess, cache, enc["attention_mask"].bool())
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        with torch.no_grad():
            out = model.generate(**enc, past_key_values=cache, max_new_tokens=a.max_new_tokens, do_sample=False,
                                 pad_token_id=S.EOT, eos_token_id=S.IM_END,
                                 logits_processor=LogitsProcessorList([kvp, dec]))
        torch.cuda.synchronize(); wall = time.time() - t0
        kv65.CURRENT["sess"] = None
        new = out[:, enc["input_ids"].shape[1]:].tolist()
        ent, top1, marg, ptok, nk = (torch.stack(x, 1) for x in (dec.ent, dec.top1, dec.marg, dec.p_tok, dec.n_kept))
        btok = 0
        for j, ((i, q, gold), gid) in enumerate(zip(batch, new)):
            r = S.score_ids(gid, gold, a.max_new_tokens, lambda x: tok.decode(x, skip_special_tokens=False))
            n = r["n_tokens"]; btok += n
            e, t1, m, pt = ent[j, :n], top1[j, :n], marg[j, :n], ptok[j, :n]
            traces[f"{i}_margin"] = m.numpy().astype(np.float16); traces[f"{i}_ent"] = e.numpy().astype(np.float16)
            ta = r["think_end_pos"]
            row = {"model": "2B", "arm": a.arm, "decoder": a.decoder, "idx": i, "split": "train", "gold": gold,
                   **{k: r[k] for k in ("answer", "correct", "ftype", "n_tokens", "stopped", "think_closed",
                                        "think_end_pos", "n_think_end", "hit_cap", "eos_in_last_slot", "answer_any")},
                   "repeat_ratio": repeat_ratio(r["ids"]), "ent_mean": float(e.mean()), "ent_last256": float(e[-256:].mean()),
                   "top1_mean": float(t1.mean()), "p_tok_mean": float(pt.mean()),
                   "logp_tok_sum": float(torch.log(pt.double().clamp_min(1e-300)).sum()),
                   "margin_median": float(m.median()), "margin_mean": float(m.mean()),
                   "low_margin_frac": float((m < 0.5).float().mean()),
                   "answer_margin": (float(marg[j, n - 2]) if n >= 2 else None),
                   "prompt_len": int(enc["attention_mask"][j].sum()),
                   "ids": r["ids"]}
            f.write(json.dumps(row) + "\n")
        f.flush()
        batches.append({"n": len(batch), "wall_s": wall, "gen_tokens": btok, "steps": len(new[0]),
                        "tok_per_s": btok / wall, "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2 ** 30,
                        "kv_quant_tokens_layer0": sess.qtok})
        print(json.dumps(batches[-1]), flush=True)
        del cache, sess, kvp, out, dec
        torch.cuda.empty_cache()
    np.savez_compressed(a.out.replace(".jsonl", ".traces.npz"), **traces)
    rows = [json.loads(l) for l in open(a.out)]
    info = {"arm": a.arm, "decoder": a.decoder, "n": len(rows), "bs": a.bs, "batches": batches,
            "gen_tokens": sum(b["gen_tokens"] for b in batches), "wall_s": sum(b["wall_s"] for b in batches),
            "acc": sum(r["correct"] for r in rows) / len(rows), "cap_rate": sum(r["hit_cap"] for r in rows) / len(rows),
            "gpu": torch.cuda.get_device_name(0), "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES")}
    info["tok_per_s"] = info["gen_tokens"] / info["wall_s"]
    json.dump(info, open(a.out.replace(".jsonl", ".info.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "batches"}))


if __name__ == "__main__":
    main()
