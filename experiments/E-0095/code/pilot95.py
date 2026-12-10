"""E-0095 pilot report: per model and arm: wall seconds per cell (8 items, bs 8), tokens, tokens/s, cap rate; paired discordance of ours vs awqonly on think (8 items);
the attainable 95% interval half-width 1.96 * sqrt(d / n) for n in (300, 200, 150) at the pilot discordance and at a floor of 0.10; writes results/pilot/pilot.md."""
import json, os, glob
E = os.environ["E95"]; MK = ["q35_4b", "q35_2b", "q3_4b", "q3_17b"]; L = ["# E-0095 timing pilot (first 8 items per cell, bs 8)", "", "| model | arm | endpoint | n | wall s | gen tokens | tok/s | cap rate | acc |", "|---|---|---|---|---|---|---|---|---|"]
rows = {}
for K in MK:
    for A in ("awqonly", "awqclipstd"):
        for ep in ("nothink_greedy", "think_sample"):
            p = f"{E}/results/pilot/raw/{K}/{A}/{A}_{ep}"
            if not os.path.exists(p + ".info.json"): continue
            i = json.load(open(p + ".info.json")); r = [json.loads(l) for l in open(p + ".jsonl")]; rows[(K, A, ep)] = {x["idx"]: x for x in r}
            wall = i.get("wall_s") or i.get("run_stats", {}).get("wall_s") or 0; tk = sum(x["n_tokens"] for x in r)
            L.append(f"| {K} | {A} | {ep} | {len(r)} | {wall:.0f} | {tk} | {tk / max(wall, 1):.0f} | {i['cap_rate']:.2f} | {i['acc']:.3f} |")
L += ["", "## paired discordance, think, ours (awqclipstd) vs awqonly, and attainable 95% half-width 1.96*sqrt(d/n)", "", "| model | pilot n | ours-only / awqonly-only | d (pilot) | hw n=300 | hw n=200 | hw n=150 | hw n=300 at d=0.10 | hw n=300 at d=0.20 |", "|---|---|---|---|---|---|---|---|---|"]
for K in MK:
    o, b = rows.get((K, "awqclipstd", "think_sample")), rows.get((K, "awqonly", "think_sample"))
    if not o or not b: continue
    us = sorted(o); a = sum(1 for i in us if o[i]["correct"] and not b[i]["correct"]); c = sum(1 for i in us if b[i]["correct"] and not o[i]["correct"]); d = (a + c) / len(us)
    hw = lambda n, dd: 1.96 * (dd / n) ** .5
    L.append(f"| {K} | {len(us)} | {a} / {c} | {d:.3f} | {hw(300, d):.3f} | {hw(200, d):.3f} | {hw(150, d):.3f} | {hw(300, .10):.3f} | {hw(300, .20):.3f} |")
L += ["", "NO HARM needs the lower bound of (ours - awqonly) above -0.05: with a true difference near 0 this needs a half-width below 0.05, i.e. d below 0.0007 * n (n = 300: d < 0.19; n = 200: d < 0.13)."]
os.makedirs(f"{E}/results/pilot", exist_ok=True); open(f"{E}/results/pilot/pilot.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
