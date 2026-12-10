"""Select the 32 development traces and the A / B split (seed 79079) before anything runs. BF16 4B sampled thinking
traces on GSM8K train: E-0067 raw/fp.jsonl, then E-0066 4B_bf16_sample_think for items E-0067 does not have.
Eligible: prompt + generated >= 8193 tokens (8192 fed + last target). -> results/traces.pt, results/traces.json"""
import json, os, numpy as np, torch
from datasets import load_dataset
from transformers import AutoTokenizer
E = "/SSD/actquant_rloop/work/rloop/experiments"
SUF = "\nPlease reason step by step, and put your final answer within \\boxed{}."
tok = AutoTokenizer.from_pretrained(os.environ["M4B"])
ds = load_dataset("openai/gsm8k", "main", split="train")
el, seen, n_all = {}, set(), {}
for src, f in (("E-0067", f"{E}/E-0067/results/raw/fp.jsonl"),
               ("E-0066", f"{E}/E-0066/results/full/raw/4B_bf16_sample_think.jsonl")):
    for l in open(f):
        r = json.loads(l); i = r["idx"]
        if (src, i) in n_all or i in seen: continue
        n_all[(src, i)] = len(r["ids"])
        p = tok.apply_chat_template([{"role": "user", "content": ds[i]["question"] + SUF}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=True)
        pi = tok(p).input_ids
        x = pi + r["ids"]
        if len(x) >= 8193:
            el[i] = dict(idx=i, src=src, prompt_len=len(pi), total=len(x), correct=r.get("correct"), ids=x[:8193])
    seen |= {i for s, i in n_all if s == src}
ids = sorted(el); perm = np.random.default_rng(79079).permutation(len(ids))[:32]
sel = [el[ids[j]] for j in perm]
h = len(sel) // 2
meta = []
for k, r in enumerate(sel):
    x = r["ids"]; s = r["split"] = "A" if k < h else "B"
    def rep(a):   # share of the window's 16-grams already seen earlier in the trace
        prev = {tuple(x[t:t + 16]) for t in range(a - 16)}
        return float(np.mean([tuple(x[t:t + 16]) in prev for t in range(a, a + 497)]))
    r["rep2k"], r["rep8k"] = rep(2048), rep(7680)
    meta.append({k2: v for k2, v in r.items() if k2 != "ids"})
torch.save(dict(ids=torch.tensor([r["ids"] for r in sel]), meta=meta), "results/traces.pt")
json.dump(dict(n_eligible=len(ids), n=len(sel), seed=79079, meta=meta), open("results/traces.json", "w"), indent=0)
print("eligible", len(ids), "used", len(sel)); [print(m) for m in meta]
