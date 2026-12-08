"""E-0049 report helper (stdlib, seconds): naive4 NaN count, per-level gen accuracy (subject / level), failure-type
contrasts and quoted win / loss examples for gga4 vs uni4 and gga6 vs uni6. Writes results/examples.md."""
import collections
import glob
import json
import math
import os

R = os.path.join(os.path.dirname(__file__), "..", "results")


def rows(ph):
    return [json.loads(x) for f in sorted(glob.glob(f"{R}/{ph}/shard*.jsonl")) for x in open(f) if x.strip()]


TF, GEN, LK = rows("tf"), rows("gen"), rows("lookup")
out = []
P = out.append

# naive4 non-finite
for ph, rs, key in (("tf", TF, "nll"), ("lookup", LK, "nll")):
    n = [r for r in rs if r["arm"] == "naive4"]
    bad = [r for r in n if not math.isfinite(r[key])]
    fin = [r[key] for r in n if math.isfinite(r[key])]
    P(f"- naive4 {ph}: {len(bad)}/{len(n)} non-finite {key} (a target token with prob 0); finite mean {sum(fin)/len(fin):.4f}"
      f" over {len(fin)}")
# naive4 finite-paired tf vs uni4
tfi = collections.defaultdict(dict)
for r in TF:
    tfi[r["idx"]][r["arm"]] = r
ds = [v["uni4"]["nll"] - v["naive4"]["nll"] for v in tfi.values() if math.isfinite(v["naive4"]["nll"])]
m = sum(ds) / len(ds); se = math.sqrt(sum((d - m) ** 2 for d in ds) / (len(ds) - 1) / len(ds))
P(f"- uni4 - naive4 tf NLL over finite items: {m:+.4f} (SE {se:.4f}, n {len(ds)})")

gi = collections.defaultdict(dict)
for r in GEN:
    gi[r["idx"]][r["arm"]] = r
# per level / subject accuracy for key arms
ARMS = ["fp", "uni4", "uni4p", "gga4_eq", "gga4", "uni6", "uni6p", "gga6_eq", "gga6"]
for fac in ("level", "subject"):
    levels = sorted({r[fac] for r in GEN})
    P(f"\n### Free-running accuracy by {fac}\n")
    P(f"| {fac} | n | " + " | ".join(ARMS) + " |")
    P("|---" * (len(ARMS) + 2) + "|")
    for lv in levels:
        it = [v for v in gi.values() if v["fp"][fac] == lv]
        P(f"| {lv} | {len(it)} | " + " | ".join(f"{sum(v[a]['correct'] for v in it)/len(it):.2f}" for a in ARMS) + " |")

# tf per-item diffs vs trace length
P("\n### Teacher-forced gga4-uni4 NLL by trace length (n_tok)\n")
P("| n_tok bin | n | mean diff | gga4 better |")
P("|---|---|---|---|")
for lo, hi in ((0, 1024), (1024, 2048), (2048, 10 ** 9)):
    it = [v for v in tfi.values() if lo <= v["gga4"]["n_tok"] < hi]
    if it:
        d = [v["gga4"]["nll"] - v["uni4"]["nll"] for v in it]
        P(f"| [{lo},{hi}) | {len(it)} | {sum(d)/len(d):+.4f} | {sum(x < 0 for x in d)}/{len(d)} |")


def clip(t, n=260):
    t = t.replace("\n", " ")
    return t if len(t) <= 2 * n else t[:n] + " … " + t[-n:]


for x, y in (("gga4", "uni4"), ("gga6", "uni6")):
    P(f"\n### Free-running {x} vs {y}: transitions and examples\n")
    tr = collections.Counter((v[y]["ftype"], v[x]["ftype"]) for v in gi.values())
    P(f"- ({y} ftype -> {x} ftype) counts where they differ: " +
      ", ".join(f"{a}->{b}: {c}" for (a, b), c in sorted(tr.items()) if a != b))
    wins = [v for v in gi.values() if v[x]["correct"] and not v[y]["correct"]]
    losses = [v for v in gi.values() if v[y]["correct"] and not v[x]["correct"]]
    for tag, sel in (("win", wins[:2]), ("loss", losses[:1])):
        for v in sel:
            a, b = v[x], v[y]
            P(f"- **{tag}** idx {a['idx']} ({a['subject']}, L{a['level']}), gold `{a['gold']}`:")
            P(f"  - {x}: pred `{a['pred']}`, {a['ftype']}, {a['n_gen']} tok, tf NLL {tfi[a['idx']][x]['nll']:.4f}, "
              f"KL {tfi[a['idx']][x]['kl']:.4f}: \"{clip(a['text'][-400:], 200)}\"")
            P(f"  - {y}: pred `{b['pred']}`, {b['ftype']}, {b['n_gen']} tok, tf NLL {tfi[a['idx']][y]['nll']:.4f}, "
              f"KL {tfi[a['idx']][y]['kl']:.4f}: \"{clip(b['text'][-400:], 200)}\"")

# lookups: margin / p_gold breakdown and the smallest-margin cases
li = collections.defaultdict(dict)
for r in LK:
    li[r["pid"]][r["arm"]] = r
P("\n### Lookups: margin and p(gold first token), by length\n")
P("| arm | " + " | ".join(f"margin {L} | p_gold {L}" for L in (4096, 8192, 16384)) + " | min margin |")
P("|---" * 8 + "|")
for a in ARMS + ["naive4"]:
    cells = []
    for L in (4096, 8192, 16384):
        rs = [v[a] for v in li.values() if v[a]["L"] == L]
        cells.append(f"{sum(r['margin'] for r in rs)/len(rs):.2f} | {sum(r['p_gold_first'] for r in rs)/len(rs):.4f}")
    P(f"| {a} | " + " | ".join(cells) + f" | {min(v[a]['margin'] for v in li.values()):.2f} |")
d = sorted(li.values(), key=lambda v: v["gga4"]["nll"] - v["uni4"]["nll"])
for tag, v in (("gga4 best vs uni4", d[0]), ("gga4 worst vs uni4", d[-1])):
    a, b = v["gga4"], v["uni4"]
    P(f"- **{tag}** {a['pid']} L{a['L']}, gold `{a['gold']}`: gga4 \"{a['gen_text']}\" nll {a['nll']:.4f} margin "
      f"{a['margin']:.2f}; uni4 \"{b['gen_text']}\" nll {b['nll']:.4f} margin {b['margin']:.2f}; naive4 "
      f"\"{v['naive4']['gen_text'][:60]}\" ({v['naive4']['ftype']})")
nm = [v["naive4"] for v in li.values() if v["naive4"]["ftype"] == "malformed"][:2]
for r in nm:
    P(f"- naive4 malformed {r['pid']} L{r['L']}, gold `{r['gold']}`: \"{r['gen_text'][:80]}\" margin {r['margin']}")
ng = [v["naive4"] for v in gi.values() if v["naive4"]["ftype"] == "repetition"][:1]
for r in ng:
    P(f"- naive4 gen repetition idx {r['idx']}: \"{clip(r['text'][-300:], 150)}\"")

open(f"{R}/examples.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
