"""E-0065 failure-type counts per arm/decoder: cap rows split by whether the gold already appeared as the whole-text
answer (answer_any == gold: reached in the thinking, thinking never closed) and by loop (repeat_ratio > 0.5); position of
</think> in correct rows; signal means on paired items where kv16 is right and the arm wrong vs both right."""
import glob, json, os, sys, statistics as st
sys.path.insert(0, "/SSD/actquant_rloop/work/rloop/experiments/E-0064/code")
from scorer import equals_gold
res = sys.argv[1]
rows = {os.path.basename(f)[:-6]: {r["idx"]: r for r in map(json.loads, open(f))} for f in sorted(glob.glob(f"{res}/full/raw/*.jsonl"))}
md = ["| arm_decoder | cap | cap & gold reached in thinking | cap & loop | correct: median </think> pos | margin med (all) | low-margin frac (all) | ent last256 (cap rows) |", "|" + "---|" * 8]
for g, rr in rows.items():
    R = list(rr.values())
    cap = [r for r in R if r["hit_cap"]]
    reach = sum(equals_gold(r["answer_any"] or "", r["gold"]) for r in cap)
    loop = sum(r["repeat_ratio"] > 0.5 for r in cap)
    tp = [r["think_end_pos"] for r in R if r["correct"]]
    md.append(f"| {g} | {len(cap)} | {reach} | {loop} | {st.median(tp) if tp else '-'} | {st.mean(r['margin_median'] for r in R):.2f} | "
              f"{st.mean(r['low_margin_frac'] for r in R):.3f} | {st.mean(r['ent_last256'] for r in cap):.3f} |")
open(f"{res}/full/failtypes.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
