"""exec_5: how often each non-trivial parser branch fires on REAL completions, and every old (scorer_exec4) vs new (scorer)
disagreement. Sources: E-0063 dev rows (6 arms x 40, decoded text), E-0064 smoke raw (12 files) and dev re-check (2 files),
the last two from token ids (decoded with the model's tokenizer). Counted on the text after the first </think> (the
scored span): `final` = the branch of the last numeric token (the one that is scored), `any` = branch present anywhere
in that span. usage: python branch_count.py <out.json>"""
import base64, glob, json, os, re, sys, zlib
from collections import Counter, defaultdict
from transformers import AutoTokenizer
import scorer as N, scorer_exec4 as O

ROOT = "/SSD/actquant_rloop/work/rloop/experiments"
def branches(text):
    """branch set per token: [(branch names, value)] for every numeric token of text."""
    out = []
    for s, v, kind, m in N.tokens(text):
        b = set()
        pre, post = text[max(0, m.start() - 2):m.start()], text[m.end():m.end() + 2]
        mt = m.group(0)
        if "$" in mt or text[max(0, m.start() - 1):m.start()] == "$" or pre.endswith("\\$"): b.add("currency")
        if mt.lstrip()[:1] in "-+−–": b.add("sign")
        if kind == "fraction": b.add("fraction")
        if kind == "latex_frac": b.add("latex")
        if kind == "scientific": b.add("scientific")
        if post.lstrip()[:1] == "%" or post.startswith("\\%"): b.add("percent")
        if re.search(r"(?<!\d)\.\d", mt): b.add("leading_point")
        if v is None: b.add("undefined")
        out.append((b, v))
    return out

def post_think(text):
    return text.split("</think>", 1)[1] if "</think>" in text else None

rows = []   # (source, model, arm, idx, gold, span)
for p in sorted(glob.glob(f"{ROOT}/E-0063/results/full/dev_*.jsonl")):
    for l in open(p):
        r = json.loads(l); t = zlib.decompress(base64.b64decode(r["text_zlib_b64"])).decode()
        sp = post_think(t)
        if sp is not None: rows.append(("E0063_dev", "4B", r["arm"], r["idx"], r["gold"], sp, r["correct"]))
tok = {m: AutoTokenizer.from_pretrained(os.environ["M" + m]) for m in ("4B", "2B")}
for src, d in (("E0064_smoke", f"{ROOT}/E-0064/results/smoke/raw"), ("E0064_dev", f"{ROOT}/E-0064/results/dev_recheck")):
    for p in sorted(glob.glob(f"{d}/*_*.jsonl")):
        if ".exec" in os.path.basename(p): continue
        for l in open(p):
            r = json.loads(l); ids = r["ids"]
            if r["stop_token"] == N.IM_END: ids = ids[:-1]
            if N.THINK_END not in ids: continue
            sp = tok[r["model"]].decode(ids[ids.index(N.THINK_END) + 1:], skip_special_tokens=False)
            rows.append((src, r["model"], r["arm"], r["idx"], r["gold"], sp, r["correct"]))
fin, anyc, per = Counter(), Counter(), defaultdict(Counter)
dis, ntok, nrows = [], 0, defaultdict(int)
for src, model, arm, idx, gold, sp, stored in rows:
    nrows[src] += 1
    bs = branches(sp); ntok += len(bs)
    for b, _ in bs:
        for x in b: anyc[x] += 1; per[src][("any", x)] += 1
    if bs:
        for x in bs[-1][0]: fin[x] += 1; per[src][("final", x)] += 1
    eo = O.equals_gold(O.last_number(sp), gold); en = N.equals_gold(N.last_number(sp), gold)
    po, pn = O.last_number(sp), N.last_number(sp)
    if eo != en or po != pn:
        dis.append({"src": src, "model": model, "arm": arm, "idx": idx, "gold": gold, "old_answer": po, "new_answer": pn,
                    "old_correct": eo, "new_correct": en, "tail": sp[-120:]})
rep = {"rows_with_think_end": dict(nrows), "numeric_tokens": ntok,
       "final_token_branch_counts": dict(fin), "any_token_branch_counts": dict(anyc),
       "per_source": {s: {f"{k[0]}:{k[1]}": v for k, v in c.items()} for s, c in per.items()},
       "n_disagree": len(dis), "disagreements": dis}
json.dump(rep, open(sys.argv[1], "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != "disagreements"}, indent=1))
for d in dis: print(d)
