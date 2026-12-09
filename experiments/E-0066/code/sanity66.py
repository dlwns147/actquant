"""E-0066 sanity: truncation identity. A think run with max_new 1024 (results/smoke/sanity/) must equal the first 1024
generated tokens of the max_new 2048 smoke run (results/smoke/raw/) on the same items and cell (expected: 0 differing
token positions; tolerance 0), and score66 at cap 1024 on the 2048-run must give the same ftype / answer as the 1024-run.
Also checks the nothink prompt ends with an empty think block and the think prompt with an open <think>."""
import json, os, sys
from transformers import AutoTokenizer
import score66
R = sys.argv[1]
tok = AutoTokenizer.from_pretrained(os.environ["M2B"])
dec = lambda x: tok.decode(x, skip_special_tokens=False)
out = {}
for c in ("bf16", "kv2"):
    short = {json.loads(l)["idx"]: json.loads(l) for l in open(f"{R}/sanity/2B_{c}_sample_think1024.jsonl")}
    long_ = {json.loads(l)["idx"]: json.loads(l) for l in open(f"{R}/raw/2B_{c}_sample_think.jsonl")}
    res = []
    for i in short:
        a, b = short[i]["ids"], long_[i]["ids"][:1024]
        n = min(len(a), len(b))
        diff = sum(x != y for x, y in zip(a[:n], b[:n])) + abs(len(a) - len(b))
        first = next((k for k in range(n) if a[k] != b[k]), None)
        s = score66.score(long_[i]["ids"], long_[i]["gold"], 1024, "think", dec)
        res.append({"idx": i, "len_short": len(a), "len_long_trunc": len(b), "n_diff_positions": diff, "first_diff": first,
                    "ftype_short": short[i]["ftype"], "ftype_trunc": s["ftype"], "ans_short": short[i]["answer"],
                    "ans_trunc": s["answer"], "pass": diff == 0 and short[i]["ftype"] == s["ftype"] and short[i]["answer"] == s["answer"]})
    out[c] = res
pt = {}
for mode in ("think", "nothink"):
    pt[mode] = json.load(open(f"{R}/raw/2B_bf16_sample_{mode}.info.json"))["prompt_tail_example"][-40:]
out["prompt_tails"] = pt
out["prompt_ok"] = pt["nothink"].rstrip().endswith("</think>") and pt["think"].rstrip().endswith("<think>")
out["pass"] = all(r["pass"] for c in ("bf16", "kv2") for r in out[c]) and out["prompt_ok"]
json.dump(out, open(f"{R}/sanity.json", "w"), indent=1)
print(json.dumps(out, indent=1))
