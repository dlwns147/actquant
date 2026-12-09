"""exec_3/4: rescore saved completions (token ids in the rows) with the current scorer.py; no generation.
usage: python rescore.py <dir> <out_report.json>   Rewrites each <model>_<arm>.jsonl in place (scorer fields only) and its
info.json acc / cap_rate; the old rows are kept in <name>.exec3.jsonl. Reports old vs new correct counts per file."""
import glob, json, os, sys
import os as _os
from transformers import AutoTokenizer
import scorer as S
d, outp = sys.argv[1], sys.argv[2]
tok = {m: AutoTokenizer.from_pretrained(_os.environ["M" + m]) for m in ("4B", "2B")}
rep = {}
for p in sorted(glob.glob(f"{d}/*_*.jsonl")):
    if ".exec" in os.path.basename(p): continue
    rows = [json.loads(l) for l in open(p)]
    os.replace(p, p.replace(".jsonl", ".exec3.jsonl"))
    new, ch = [], []
    for r in rows:
        s = S.score_ids(r["ids"], r["gold"], 4096, lambda x: tok[r["model"]].decode(x, skip_special_tokens=False))
        assert s["ids"] == r["ids"] and s["hit_cap"] == r["hit_cap"]
        o = (r["answer"], r["correct"], r["ftype"])
        for k in ("answer", "correct", "ftype", "answer_any"): r[k] = s[k]
        if o != (r["answer"], r["correct"], r["ftype"]): ch.append({"idx": r["idx"], "old": o, "new": (r["answer"], r["correct"], r["ftype"])})
        new.append(r)
    with open(p, "w") as f:
        for r in new: f.write(json.dumps(r) + "\n")
    ip = p.replace(".jsonl", ".info.json")
    if os.path.exists(ip):
        i = json.load(open(ip)); i["acc"] = sum(r["correct"] for r in new) / len(new); json.dump(i, open(ip, "w"), indent=1)
    rep[os.path.basename(p)] = {"n": len(rows), "old_correct": sum(1 for _ in [0] for r in map(json.loads, open(p.replace(".jsonl", ".exec3.jsonl"))) if r["correct"]),
                                "new_correct": sum(r["correct"] for r in new), "changed": ch}
json.dump(rep, open(outp, "w"), indent=1)
for k, v in rep.items(): print(k, v["n"], v["old_correct"], "->", v["new_correct"], len(v["changed"]), "changed")
