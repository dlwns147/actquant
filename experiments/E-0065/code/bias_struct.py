"""E-0065 item 2: structure of the predicted Jensen bias under the registered KV2 quantizer, per layer and head.

Sequences: the first --n_items dev items of the kv16 greedy run (prompt + generated ids, truncated to --max_len tokens),
one BF16 teacher-forced forward (B=1, no cache quantization) with kv65's capture hook -> post-RoPE q [Hq, T, d], k [Hkv, T, d]
of the 6 full-attention layers. KIVI-2 K groups are fixed at absolute positions (32 tokens). At a decode position t
(every 32nd position after the prompt) the cache holds n = t+1 tokens: quantized [0, target), target = ((n-32)//32)*32,
BF16 window [target, n) (E-0061's schedule).
Per (layer, head, t): logits s_i = q_t.k_i / sqrt d; quantized logits s^_i (K^ = e61.fq_masked 2 bit); Taylor
b_i = sum_c q_c^2 D_ic^2 / (24 d), exact b_i = sum_c log(sinh a / a); window b = 0.
Recorded: sd(s) over the n tokens; within-group sd of b (0 by construction, measured); between-group sd of b over the
quantized groups; mean b over quantized tokens (= the quantized-vs-window gap, window b = 0); sd of b over all n tokens;
attention mass on the window under p = softmax(s), softmax(s + b) (injection), softmax(s^) (KV2 K), softmax(s^ - b)
(corrections), softmax(s_rot) (rot2 K); TV distances to p; the attention-mass-weighted mean of (s^ - s) over the
quantized tokens (the realized logit shift) vs the p-weighted mean of b.
Output: results/full/bias_struct.json (per layer x head medians and per-item rows) + bias_struct.md."""
import argparse, json, math, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoModelForCausalLM, AutoTokenizer
import kv65
from e61 import fq_masked

p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--n_items", type=int, default=16)
p.add_argument("--max_len", type=int, default=2048)
p.add_argument("--out", required=True)
a = p.parse_args()
MODEL = "/SSD/huggingface/Qwen/Qwen3.5-2B"
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
kv65.install()
tc = getattr(model.config, "text_config", model.config)
att = [i for i, t in enumerate(tc.layer_types) if t == "full_attention"]
d = tc.head_dim
G = 32
rows_src = [json.loads(l) for l in open(a.src)][: a.n_items]
from datasets import load_dataset
ds = load_dataset("openai/gsm8k", "main", split="train")
H = kv65.hadamard(d, "cuda")


def tv(x, y):
    return 0.5 * (x - y).abs().sum(-1)


recs = []
for r in rows_src:
    q = ds[r["idx"]]["question"]
    prompt = tok.apply_chat_template([{"role": "user", "content": q + SUFFIX}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=True)
    pid = tok(prompt).input_ids
    ids = (pid + r["ids"])[: a.max_len]
    P0 = len(pid)
    cap = {}
    kv65.CURRENT["capture"] = cap
    with torch.no_grad():
        model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False, logits_to_keep=1)
    kv65.CURRENT["capture"] = None
    T = len(ids)
    ng_all = T // G
    tpos = torch.arange(P0, T, 32, device="cuda")
    for li in att:
        Q, K = cap[li]
        Q, K = Q[0].float(), K[0]                                   # [Hq, T, d], [Hkv, T, d] bf16
        Kc = K[:, : ng_all * G]
        Kq = K.clone()
        Kq[:, : ng_all * G] = fq_masked(Kc[None], 2, G, -2, None)[0]
        Kr = K.clone()
        Kr[:, : ng_all * G] = kv65.rot_quant(Kc, 2, H)
        st = kv65.k_step(Kc[None], 2)[0]                            # [Hkv, ng_all, d]
        Kf, Kqf, Krf = K.float(), Kq.float(), Kr.float()
        for h in range(Q.shape[0]):
            kh = h // (Q.shape[0] // K.shape[0])
            qt = Q[h, tpos]                                         # [P, d]
            s = qt @ Kf[kh].T / math.sqrt(d)                        # [P, T]
            sq = qt @ Kqf[kh].T / math.sqrt(d)
            sr = qt @ Krf[kh].T / math.sqrt(d)
            bt_g = (qt * qt) @ (st[kh] ** 2).T / (24 * d)           # [P, ng_all]
            be_g = kv65.log_sinhc((qt[:, None, :].abs() * st[kh][None] / (2 * math.sqrt(d))).double()).sum(-1).float()
            for j, t in enumerate(tpos.tolist()):
                n = t + 1
                tgt = ((n - G) // G) * G if n > G else 0
                ngq = tgt // G
                if ngq < 2:
                    continue
                sj, sqj, srj = s[j, :n], sq[j, :n].clone(), sr[j, :n].clone()
                sqj[tgt:] = sj[tgt:]
                srj[tgt:] = sj[tgt:]
                bt = torch.zeros(n, device="cuda"); bt[:tgt] = bt_g[j, :ngq].repeat_interleave(G)
                be = torch.zeros(n, device="cuda"); be[:tgt] = be_g[j, :ngq].repeat_interleave(G)
                p0 = torch.softmax(sj, -1)
                pin = torch.softmax(sj + bt, -1)
                pq = torch.softmax(sqj, -1)
                pct = torch.softmax(sqj - bt, -1)
                pce = torch.softmax(sqj - be, -1)
                pr = torch.softmax(srj, -1)
                wq = p0[:tgt] / p0[:tgt].sum().clamp_min(1e-30)
                recs.append(dict(idx=r["idx"], layer=li, head=h, t=t, n=n, n_q=tgt,
                                 sd_s=float(sj.std()), sd_b_all=float(bt.std()),
                                 sd_b_between=float(bt_g[j, :ngq].std()), sd_b_within=0.0,
                                 b_mean_q=float(bt_g[j, :ngq].mean()), b_max_q=float(bt_g[j, :ngq].max()),
                                 be_mean_q=float(be_g[j, :ngq].mean()), sd_be_between=float(be_g[j, :ngq].std()),
                                 win_mass_fp=float(p0[tgt:].sum()), win_mass_inject=float(pin[tgt:].sum()),
                                 win_mass_kv2=float(pq[tgt:].sum()), win_mass_corr=float(pct[tgt:].sum()),
                                 tv_inject=float(tv(p0, pin)), tv_kv2=float(tv(p0, pq)), tv_corr_taylor=float(tv(p0, pct)),
                                 tv_corr_exact=float(tv(p0, pce)), tv_rot2=float(tv(p0, pr)),
                                 shift_realized=float((wq * (sqj[:tgt] - sj[:tgt])).sum()),
                                 shift_pred=float((wq * bt[:tgt]).sum())))
        del Q, K, Kq, Kr, Kf, Kqf, Krf
    torch.cuda.empty_cache()
    print(r["idx"], T, len(recs), flush=True)

keys = ["sd_s", "sd_b_all", "sd_b_between", "sd_b_within", "b_mean_q", "be_mean_q", "sd_be_between", "win_mass_fp",
        "win_mass_inject", "win_mass_kv2", "win_mass_corr", "tv_inject", "tv_kv2", "tv_corr_taylor", "tv_corr_exact",
        "tv_rot2", "shift_realized", "shift_pred"]
agg = {}
for li in att:
    for h in list(range(8)) + ["all"]:
        rr = [x for x in recs if x["layer"] == li and (h == "all" or x["head"] == h)]
        if not rr:
            continue
        m = {k: float(np.median([x[k] for x in rr])) for k in keys}
        m["n"] = len(rr)
        m["ratio_sd_b_over_sd_s"] = float(np.median([x["sd_b_all"] / x["sd_s"] for x in rr]))
        m["ratio_tv_inject_over_tv_kv2"] = float(np.median([x["tv_inject"] / max(x["tv_kv2"], 1e-12) for x in rr]))
        m["frac_tv_corr_lt_kv2"] = float(np.mean([x["tv_corr_taylor"] < x["tv_kv2"] for x in rr]))
        m["corr_shift_realized_pred"] = float(np.corrcoef([x["shift_realized"] for x in rr], [x["shift_pred"] for x in rr])[0, 1])
        agg[f"L{li}_h{h}"] = m
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({"agg": agg, "recs": recs, "items": [r["idx"] for r in rows_src], "max_len": a.max_len}, open(a.out, "w"))
md = ["| layer/head | n | sd s | sd b (all) | sd b between grp | sd b within | mean b (q vs win gap) | b exact mean | "
      "sd b / sd s | win mass FP / inj / KV2 / corr | TV inj | TV KV2 | TV corr T / E | TV rot2 | TVinj/TVkv2 | "
      "realized vs pred shift (corr) |", "|" + "---|" * 16]
for k, m in agg.items():
    md.append(f"| {k} | {m['n']} | {m['sd_s']:.2f} | {m['sd_b_all']:.4f} | {m['sd_b_between']:.4f} | {m['sd_b_within']:.0f} | "
              f"{m['b_mean_q']:.4f} | {m['be_mean_q']:.4f} | {m['ratio_sd_b_over_sd_s']:.4f} | {m['win_mass_fp']:.3f} / "
              f"{m['win_mass_inject']:.3f} / {m['win_mass_kv2']:.3f} / {m['win_mass_corr']:.3f} | {m['tv_inject']:.4f} | "
              f"{m['tv_kv2']:.4f} | {m['tv_corr_taylor']:.4f} / {m['tv_corr_exact']:.4f} | {m['tv_rot2']:.4f} | "
              f"{m['ratio_tv_inject_over_tv_kv2']:.3f} | {m['shift_realized']:+.4f} vs {m['shift_pred']:+.4f} "
              f"({m['corr_shift_realized_pred']:+.2f}) |")
open(a.out.replace(".json", ".md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
