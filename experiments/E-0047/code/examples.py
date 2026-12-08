"""examples.py — read results/outputs.jsonl, print failure overlaps, restore per prompt, and quoted examples per arm."""
import json, sys, collections
R = sys.argv[1]
rows = [json.loads(l) for l in open(f"{R}/outputs.jsonl")]
key = lambda r: (r["phase"], r["model"], r["arm"])
by = collections.defaultdict(dict)
for r in rows:
    by[(r["phase"], r["model"])].setdefault(r["pid"], {})[r["arm"]] = r

def fmt(r):
    return (f'{r["model"]} {r["arm"]} pid={r["pid"]} L={r["L"]} gold="{r["gold"]}" gen={json.dumps(r["gen_text"])} '
            f'ftype={r["ftype"]} parsed={r.get("parsed_rec")} target={r.get("target")} top_rec={r.get("top_rec")} '
            f'margin={r["margin"]:.2f} p_gold_first={r["p_gold_first"]:.3f} nll={r["nll"]:.3f}')

print("## non-correct rows in main / c0146_eval, with the FP row of the same prompt")
for (ph, m), d in sorted(by.items()):
    if ph not in ("main", "c0146_eval"): continue
    arms = sorted({a for v in d.values() for a in v})
    for a in arms:
        bad = [v for v in d.values() if a in v and v[a]["ftype"] != "correct"]
        print(f"### {ph} {m} {a}: {len(bad)} non-correct; ftypes {collections.Counter(v[a]['ftype'] for v in bad)}")
        for v in bad[:3] if a in ("dir4", "dir6") else bad[:8]:
            print("  ", fmt(v[a]))
            if a != "fp": print("     fp:", fmt(v["fp"]))
    # overlap of wrong pids
    wr = {a: {p for p, v in d.items() if a in v and v[a]["ftype"] != "correct"} for a in arms}
    print(f"### overlap {ph} {m}:", {a: sorted(s) for a, s in wr.items() if s and len(s) < 15})
    # margin-drop vs fp, sign of flips among correct
    for a in arms:
        if a == "fp": continue
        dm = [v["fp"]["margin"] - v[a]["margin"] for v in d.values() if a in v and "fp" in v]
        if dm:
            dm.sort(); n = len(dm)
            print(f"   margin drop {a}: mean {sum(dm)/n:.3f} median {dm[n//2]:.3f} p95 {dm[int(.95*n)]:.3f} max {dm[-1]:.3f}")
    # gen length
    for a in arms:
        ng = [v[a]["n_gen"] for v in d.values() if a in v]
        print(f"   n_gen {a}: mean {sum(ng)/len(ng):.2f} max {max(ng)}")

print("## restore per prompt")
d = by[("restore", "Qwen3.5-4B")]
for p, v in d.items():
    base = v["all4_wb"]
    fixed = sorted(int(a[9:]) for a in v if a.startswith("restore_L") and v[a]["ftype"] == "correct" and base["ftype"] != "correct")
    rec = {a[9:]: round(v[a]["margin"] - base["margin"], 2) for a in v if a.startswith("restore_L")}
    top = sorted(rec.items(), key=lambda x: -x[1])[:3]
    print(f'  {p} L={base["L"]} base={base["ftype"]} margin={base["margin"]:.2f} flags={base.get("extra_margin_only")} '
          f'fixed_by={fixed} top3_recovery={top}')
