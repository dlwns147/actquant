"""Markdown tables for report.md from results/metrics.json (+ examples from results/raw). usage: python code/summary.py"""
import json
import os

import numpy as np
from transformers import AutoTokenizer

import analyze as A

M = json.load(open("results/metrics.json"))
f = lambda v: "nan" if v is None or not np.isfinite(v) else f"{v:+.4f}"   # noqa: E731
print("## half-lives (tokens)")
print("layer-0 gate-only per head:", [round(x, 1) for x in M["half_lives_l0"]["per_head"]])
print("layer-0 effective per head:", M["eff_half_lives"]["0"]["per_head"])
print("refs:", {k: round(v, 1) for k, v in M["refs"].items()})
print("| layer | gate median | gate max | eff median | eff max | ||E|| ratio @256 | @1024 | @2047 |")
print("|---|---|---|---|---|---|---|---|")
for l, e in M["eff_half_lives"].items():
    g = M["half_lives_all_gdn"][l]
    r = e["norm_ratio_at"]
    print(f"| {l} | {g['median']:.0f} | {g['max']:.3g} | {e['median']:.0f} | {e['max']:.0f} | {r['256']:.3f} | {r['1024']:.3f} | {r['2047']:.4f} |")
print("\n## excess NLL (nats) per arm and window: mean (SE) [lo95] | pg19 | freelaw | argmax-flip rate")
for ref in M["refs"]:
    print(f"windows {ref}: {M['windows_' + ref]}")
arms = ["l0q4", "l12q4", "l20q4", "l0q6", "kvswap", "recip"]
wins = list(A.FIXED) + [f"{w}_{r}" for r in M["refs"] for w in ("hl1", "hl5", "hl20", "hl100", "ge20")]
print("| arm | window | all mean (SE) | lo95 | n<0 | pg19 mean (SE) | freelaw mean (SE) | flip |")
print("|---|---|---|---|---|---|---|---|")
for a in arms:
    for w in wins:
        v = M["excess"].get(f"{a}|{w}")
        if v is None or "mean" not in v["all"]:
            if v is not None and a == "l0q4":
                print(f"| {a} | {w} | not measurable | | | | | |")
            continue
        al, p, fl = v["all"], v["pg19"], v["freelaw"]
        print(f"| {a} | {w} | {f(al['mean'])} ({al['se']:.4f}) | {f(al['lo95'])} | {al['n_neg']} | {f(p['mean'])} ({p['se']:.4f}) | "
              f"{f(fl['mean'])} ({fl['se']:.4f}) | {v['flip']:.3f} |")
print("\n## fractions (removed by KV swap, carried by reciprocal), paired bootstrap 95%")
print("| window | subset | removed [lo, hi] | carried [lo, hi] | removed-carried | n for +/-0.12 (rem / car) | n for +/-0.15 |")
print("|---|---|---|---|---|---|---|")
for w, d in M["fractions"].items():
    if not isinstance(d, dict):
        print(f"| {w} | all | {d} | | | | |")
        continue
    for sub in ("all", "pg19", "freelaw"):
        x = d[sub]
        if not x:
            continue
        r, c, s = x["removed"], x["carried"], x["sum_removed_minus_carried"]
        print(f"| {w} | {sub} | {r['value']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | {c['value']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] | "
              f"{s['value']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}] | {r['n_for_012']} / {c['n_for_012']} | {r['n_for_015']} / {c['n_for_015']} |")
print("\n## cost", json.dumps(M["cost"]["sec_per_doc"]), "total_sec", M["cost"]["total_sec"], M["cost"]["gpu"],
      "max_mem_gb", round(M["cost"]["max_mem_gb"], 1))
# examples
D = A.load("results/raw")
tok = AutoTokenizer.from_pretrained(os.environ["M2B"])
ids = {m["doc"]: i for i, m in enumerate(__import__("torch").load("results/docs.pt")["meta"])}
X = __import__("torch").load("results/docs.pt")["ids"]
docs = list(D["docs"])
fp = D["fp.nll"]
TR = A.TR
print("\n## failure types (per stream, counts over 64 docs x steps)")
for a in arms:
    e = D[f"{a}.nll"] - fp
    sl = slice(TR, None) if a in ("kvswap", "recip") else slice(None)
    pre = e[:, :TR] if a not in ("kvswap", "recip") else None
    post = e[:, TR:]
    fl = (D[f"{a}.argmax"] != D["fp.argmax"])
    line = f"{a}: post tokens excess>1 nat {int((post > 1).sum())}, excess<-1 {int((post < -1).sum())}, post flips {int(fl[:, TR:].sum())}"
    if pre is not None:
        line += f"; pre tokens excess>1 {int((pre > 1).sum())}, pre flips {int(fl[:, :TR].sum())}"
        # repetition-type check: FP argmax vs arm argmax equal to the previous input token (copy failure)
        prev = np.stack([X[ids[d]][4096:4096 + A.S].numpy() for d in docs])
        cp = (D[f"{a}.argmax"][:, :TR] == prev[:, :TR]) & fl[:, :TR]
        line += f"; pre flips where arm argmax == current input token (echo) {int(cp.sum())}"
    print(line)
print("\n## examples")
for a in ("l0q4", "kvswap", "recip"):
    e = D[f"{a}.nll"] - fp
    tail = np.nanmean(e[:, TR + 256:], 1)
    for lab, j in (("largest tail", int(np.nanargmax(tail))), ("smallest tail", int(np.nanargmin(tail)))):
        d = docs[j]
        st = TR + 256 + int(np.nanargmax(e[j, TR + 256:]))
        x = X[ids[d]]
        ctx = tok.decode(x[4096 + st - 12:4097 + st]); tgt = tok.decode(x[4097 + st:4098 + st])
        print(f"- {a} {lab}: {d} tail mean excess {tail[j]:+.4f}; worst post step {st}: context ...{ctx!r} -> target {tgt!r}; "
              f"NLL fp {fp[j, st]:.3f} vs {a} {D[a + '.nll'][j, st]:.3f}; margin fp {D['fp.margin'][j, st]:.2f} vs "
              f"{float(D[a + '.margin'][j, st]):.2f}; argmax fp {tok.decode([int(D['fp.argmax'][j, st])])!r} vs "
              f"{a} {tok.decode([int(D[a + '.argmax'][j, st])])!r}")
