"""E-0065: results/outputs.jsonl (one line per unit and arm: counts, ftype, answer, signals, the last 300 characters of
the decoded output, pointer to the raw row with the full ids) and results/full/examples.md (per arm and decoder: one
win = arm right / kv16 wrong, one loss = kv16 right / arm wrong, quoted tails with signals) + signal table."""
import glob, json, os, sys
from transformers import AutoTokenizer

res = sys.argv[1]
tok = AutoTokenizer.from_pretrained("/SSD/huggingface/Qwen/Qwen3.5-2B")
rows = {os.path.basename(f)[:-6]: {r["idx"]: r for r in map(json.loads, open(f))}
        for f in sorted(glob.glob(os.path.join(res, "full", "raw", "*.jsonl")))}
out = open(os.path.join(res, "outputs.jsonl"), "w")
SIG = ("n_tokens", "ftype", "answer", "gold", "hit_cap", "repeat_ratio", "margin_median", "low_margin_frac", "ent_mean",
       "ent_last256", "top1_mean", "think_end_pos")
for g, rr in rows.items():
    for i, r in rr.items():
        o = {"group": g, "unit": i, **{k: r[k] for k in SIG}, "tail": tok.decode(r["ids"][-80:])[-300:],
             "raw": f"results/full/raw/{g}.jsonl#idx={i}"}
        out.write(json.dumps(o) + "\n")
out.close()


def q(r):
    t = tok.decode(r["ids"][-60:]).replace("\n", " ⏎ ")
    return (f"idx {r['idx']} ({r['ftype']}, {r['n_tokens']} tok, ans {r['answer']} / gold {r['gold']}, rep {r['repeat_ratio']:.2f}, "
            f"margin med {r['margin_median']:.2f}, low-margin frac {r['low_margin_frac']:.3f}, ent last256 {r['ent_last256']:.3f}): "
            f"`…{t[-220:]}`")


md = ["# E-0065 examples (dev, GSM8K train): win = arm right & kv16 (same decoder) wrong; loss = kv16 right & arm wrong", ""]
for g, rr in rows.items():
    arm, dec = g.rsplit("_", 1)
    ref = rows.get(f"kv16_{dec}")
    if arm == "kv16" or ref is None:
        continue
    win = [i for i in sorted(rr) if rr[i]["correct"] and not ref[i]["correct"]]
    loss = [i for i in sorted(rr) if ref[i]["correct"] and not rr[i]["correct"]]
    md.append(f"## {g}  (wins {len(win)}, losses {len(loss)})")
    for lab, L in (("win", win[:1]), ("loss", loss[:2])):
        for i in L:
            md.append(f"- {lab}: arm {q(rr[i])}")
            md.append(f"  - kv16_{dec}: {q(ref[i])}")
    md.append("")
open(os.path.join(res, "full", "examples.md"), "w").write("\n".join(md))
print("\n".join(md)[:6000])
