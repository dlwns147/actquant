"""E-0044 aggregation (CPU): decision rows (group "all", unit "all"), two-stage bootstrap, breakdown, outputs.jsonl.
    python3 -u aggregate.py --gen DIR --panel DIR --heads DIR --out RESULTS_DIR [--allocs 0-9]
Two-stage bootstrap (4,000 resamples, seed 44046): per allocation resample its prompts (eligible indicators -> event
count weight n*_a), then resample its restore-panel events (-> d*_a, union*_a); pooled = sum n*_a x_a / sum n*_a over
allocations with panel events. Point values use the observed counts."""
import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--gen", required=True)
ap.add_argument("--panel", required=True)
ap.add_argument("--heads", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--allocs", default="0-9")
ap.add_argument("--boot", type=int, default=4000)
args = ap.parse_args()
lo, hi = map(int, args.allocs.split("-"))
OUT = Path(args.out)
A = list(range(lo, hi + 1))


def load(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


gen = {a: load(Path(args.gen) / f"gen_{a}.jsonl") for a in A}
pan = {a: load(Path(args.panel) / f"panel_{a}.jsonl") for a in A}
counts = json.loads((Path(args.panel) / "counts.json").read_text())
heads = json.loads((Path(args.heads) / "heads.json").read_text())
fp16 = json.loads((Path(args.heads) / "fp16_sanity_summary.json").read_text())
elig = {a: [int(bool(r["event"] and r["event"]["eligible"])) for r in gen[a]] for a in A}
cnt = {a: sum(elig[a]) for a in A}
ev = [e for a in A for e in pan[a]]


def pooled(field, w, sel):
    num = den = 0.0
    for a in A:
        xs = sel[a]
        if xs:
            num += w[a] * sum(x[field] for x in xs) / len(xs)
            den += w[a]
    return num / den if den else float("nan")


ind = {a: [dict(d=e["disagree"], u=e["union"], r1=int(e["r1"]["recovered"]), r2=int(e["r2"]["recovered"]),
                r3=int(e["r3"]["recovered"]), r0=int(e["r0"]["recovered"])) for e in pan[a]] for a in A}
point = {k: pooled(k, cnt, ind) for k in ("d", "u", "r0", "r1", "r2", "r3")}
rng = random.Random(44046)
boots = defaultdict(list)
for _ in range(args.boot):
    w = {a: sum(rng.choice(elig[a]) for _ in elig[a]) for a in A}
    sel = {a: [rng.choice(ind[a]) for _ in ind[a]] for a in A}
    for k in ("d", "u", "r1", "r2", "r3"):
        v = pooled(k, w, sel)
        if v == v:
            boots[k].append(v)


def ci(k):
    v = sorted(boots[k])
    if len(v) < 2:
        return [float("nan"), float("nan")]
    return [v[int(0.025 * (len(v) - 1))], v[int(0.975 * (len(v) - 1))]]


n_ev = len(ev)
repro = sum(e["r0_reproduces"] for e in ev) / n_ev if n_ev else float("nan")
m = dict(eligible_events=sum(cnt.values()), n_prompts=sum(len(gen[a]) for a in A), n_panel=n_ev,
         disagreement_d=point["d"], disagreement_d_lower95=ci("d")[0], disagreement_d_upper95=ci("d")[1],
         disagreement_d_upper95_headroom=0.27 - ci("d")[1],   # = 0.27 - upper95; '> 0' is the win row 'upper95 < 0.27' without overlapping the kill row
         union_recovery=point["u"], union_recovery_lower95=ci("u")[0], union_recovery_upper95=ci("u")[1],
         recovery_r0=point["r0"], recovery_r1=point["r1"], recovery_r1_ci95=ci("r1"), recovery_r2=point["r2"],
         recovery_r2_ci95=ci("r2"), recovery_r3=point["r3"], recovery_r3_ci95=ci("r3"),
         weight_flag=int(point["r2"] > 0.5 and point["r1"] < 0.3) if n_ev else None,
         se_bound_n300=math.sqrt(point["d"] / 300) if point["d"] == point["d"] else None,
         se_bound_n300_at_upper=math.sqrt(ci("d")[1] / 300) if ci("d")[1] == ci("d")[1] else None,
         r0_reproduces_rate=repro, sanity_r0_pass=(repro >= 0.99) if n_ev else None,
         fp16_divergence_events=fp16["divergence_events"], fp16_n=fp16["n"], sanity_fp16_pass=fp16["divergence_events"] == 0,
         n_positional_kv_heads=heads["n_positional"], restore_units=heads["n_units"], ta_tb_unit_overlap=heads["units_overlap"],
         hash_overlap=counts.get("hash_overlap"), key_overlap=counts.get("key_overlap"),
         distinct_prompt_hashes=counts.get("distinct_prompt_hashes"), bootstrap=dict(resamples=args.boot, seed=44046))
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "metrics.json").write_text(json.dumps(m, indent=1))
ALL = dict(budget="all", allocation="all", divergence_type="all", kerr_layer="all")
with open(OUT / "per_unit.jsonl", "w") as f:
    for k in ("eligible_events", "disagreement_d_lower95", "disagreement_d_upper95", "disagreement_d_upper95_headroom", "union_recovery_upper95",
              "disagreement_d", "union_recovery", "union_recovery_lower95", "recovery_r1", "recovery_r2", "recovery_r3",
              "r0_reproduces_rate", "fp16_divergence_events", "n_panel"):
        if m[k] is not None and m[k] == m[k]:
            f.write(json.dumps(dict(metric=k, group="all", unit="all", value=float(m[k]), by=ALL)) + "\n")

# ---------------- registered rows applied as written (exec_7, launch_1.md) ----------------
# scripts/score.py (kit, not edited) cannot give this prereg a decisive verdict on the full-results path: it flags every
# one-unit aggregate row as a problem (promote / kill -> invalid), and rows with no value (zero events: d / union bounds
# undefined) mark the arm short (-> hold). This file applies the prereg's rows literally: any kill row met with a defined
# value kills (the count kill eligible_events < 100 stands alone), promote needs every win row met, else hold.
import re
import yaml
pre = (Path(__file__).resolve().parent.parent / "prereg.md").read_text()
prows = yaml.safe_load(re.findall(r"```predictions\s*\n(.*?)```", pre, re.S)[-1])
vals = {k: (m[k] if m.get(k) is not None and m[k] == m[k] else None) for k in {r["metric"] for r in prows}}
chk = []
for r in prows:
    v = vals[r["metric"]]
    st = "no data" if v is None else ("met" if (v > r["threshold"] if r["direction"] == "above" else v < r["threshold"]) else "not met")
    chk.append(dict(role=r["role"], metric=r["metric"], direction=r["direction"], threshold=r["threshold"], value=v, status=st))
kill = [c for c in chk if c["role"] == "kill"]
win = [c for c in chk if c["role"] == "win"]
rv = "kill" if any(c["status"] == "met" for c in kill) else \
    "promote" if all(c["status"] == "met" for c in win) and all(c["status"] == "not met" for c in kill) else "hold"
(OUT / "registered_verdict.json").write_text(json.dumps(dict(
    verdict=rv, checks=chk, kill_reasons=[c["metric"] for c in kill if c["status"] == "met"],
    note="prereg rows applied as written by code/aggregate.py; NOT scripts/score.py (see report.md Problems)"), indent=1))

# ---------------- breakdown (descriptive) ----------------
def level_stats(es):
    n = len(es)
    if not n:
        return dict(n_panel=0)
    mean = lambda f: round(sum(f(e) for e in es) / n, 4)
    return dict(n_panel=n, d=mean(lambda e: e["disagree"]), union=mean(lambda e: e["union"]),
                r0=mean(lambda e: e["r0"]["recovered"]), r1=mean(lambda e: e["r1"]["recovered"]),
                r2=mean(lambda e: e["r2"]["recovered"]), r3=mean(lambda e: e["r3"]["recovered"]),
                r0_repro=mean(lambda e: e["r0_reproduces"]),
                r0_gold_lp=mean(lambda e: e["r0"]["summary"]["gold_lp"]), r1_gold_lp=mean(lambda e: e["r1"]["summary"]["gold_lp"]),
                r2_gold_lp=mean(lambda e: e["r2"]["summary"]["gold_lp"]), r0_margin=mean(lambda e: e["r0"]["summary"]["margin"]))


bd = dict(budget={}, allocation={}, divergence_type={}, kerr_layer={})
for b in sorted({g["budget"] for a in A for g in gen[a]}):
    aa = [a for a in A if gen[a] and gen[a][0]["budget"] == b]
    bd["budget"][b] = dict(prompts=sum(len(gen[a]) for a in aa), eligible=sum(cnt[a] for a in aa),
                           **level_stats([e for a in aa for e in pan[a]]))
for a in A:
    labels = Counter(r["label"] for r in gen[a])
    dtypes = Counter(r["event"]["divergence_type"] for r in gen[a] if r["event"] and r["event"]["eligible"])
    bd["allocation"][f"{a}:{gen[a][0]['name'] if gen[a] else '?'}"] = dict(
        prompts=len(gen[a]), eligible=cnt[a], labels=dict(labels), eligible_types=dict(dtypes),
        mean_gen_tokens=round(sum(r["n_gen"] for r in gen[a]) / max(1, len(gen[a])), 2), **level_stats(pan[a]))
for t in sorted({e["divergence_type"] for e in ev}):
    bd["divergence_type"][t] = level_stats([e for e in ev if e["divergence_type"] == t])
for l in sorted({e["kerr_max_layer"] for e in ev}):
    bd["kerr_layer"][str(l)] = level_stats([e for e in ev if e["kerr_max_layer"] == l])
(OUT / "breakdown.json").write_text(json.dumps(bd, indent=1))

with open(OUT / "outputs.jsonl", "w") as f:
    for a in A:
        for r in gen[a]:
            f.write(json.dumps(dict(kind="prompt", alloc=a, name=r["name"], budget=r["budget"], item_id=r["item_id"],
                                    prompt_hash=r["prompt_hash"], n_prompt=r["n_prompt"], label=r["label"], text=r["text"],
                                    n_gen=r["n_gen"], answer=r["answer"], eligible=bool(r["event"] and r["event"]["eligible"]),
                                    event=r["event"], first_step=r["steps"][0] if r["steps"] else None)) + "\n")
    for e in ev:
        f.write(json.dumps(dict(kind="event", **e)) + "\n")
print(json.dumps(m), flush=True)
