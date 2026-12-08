"""E-0044 known-answer contrast (CPU, synthetic, no model): feeds constructed events through the PRODUCTION aggregate.py
and checks the registered quantities against values computed by hand.
Case A (arms differ by a known amount): 2 allocations (budgets 5.155 / 5.762), 10 prompts each, 4 eligible each
(equal count weights), 4 panel events each. Synthetic recoveries ta / tb (exist only in this script):
  alloc 0: ta = 1,1,0,0  tb = 0,1,0,0   -> disagree 1,0,0,0 (0.25), union 1,1,0,0 (0.50); rec(ta)-rec(tb) = +0.25
  alloc 1: ta = 1,1,1,0  tb = 0,0,1,0   -> disagree 1,1,0,0 (0.50), union 1,1,1,0 (0.75); rec(ta)-rec(tb) = +0.50
  pooled (weights 4/4): d = 0.375, union = 0.625, true |rec(ta)-rec(tb)| = 0.375 <= d (equal here: all disagreements
  favour ta). headroom = 0.27 - d_upper95 must equal 0.27 - the reported upper bound.
Case B (arms identical): ta = tb on every event -> d = 0, d_upper95 = 0 (kill row 'd_upper95 < 0.15' met), headroom 0.27.
Case C (exec_7, zero eligible events): d / union bounds undefined (no rows written for them); the count kill row
'eligible_events < 100' must stand alone in results/registered_verdict.json (verdict kill, reason eligible_events).
Every case: registered_verdict.json must list exactly the kill rows the hand values meet.
    python3 -u known_answer.py --out DIR      (exit 1 on any mismatch)"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
args = ap.parse_args()
HERE = Path(__file__).resolve().parent


def build(root, ta, tb, n_elig=4):
    gen, pan, heads = root / "gen", root / "panel", root / "heads"
    for d in (gen, pan, heads):
        d.mkdir(parents=True, exist_ok=True)
    (heads / "heads.json").write_text(json.dumps(dict(n_positional=1, n_units=16, units_overlap=0)))
    (heads / "fp16_sanity_summary.json").write_text(json.dumps(dict(divergence_events=0, n=20)))
    (pan / "counts.json").write_text(json.dumps(dict(hash_overlap=0, key_overlap=0, distinct_prompt_hashes=20)))
    for a, budget in ((0, "5.155"), (1, "5.762")):
        with open(gen / f"gen_{a}.jsonl", "w") as f:
            for i in range(10):
                el = i < n_elig
                evt = dict(eligible=True, divergence_type="other") if el else None
                f.write(json.dumps(dict(alloc=a, name=f"ka_{a}", budget=budget, item=i, item_id=f"ka/{a}/{i}",
                                        prompt_hash=f"{a}-{i}", n_prompt=100, label="divergence" if el else "correct",
                                        text="x", n_gen=10, answer="y", event=evt, steps=[])) + "\n")
        with open(pan / f"panel_{a}.jsonl", "w") as f:
            for i in range(n_elig):
                x, y = ta[a][i], tb[a][i]
                arm = lambda r: dict(recovered=bool(r), summary=dict(gold_lp=-1.0, margin=1.0))
                f.write(json.dumps(dict(alloc=a, item=i, divergence_type="other", kerr_max_layer=0, r0_reproduces=True,
                                        r0=arm(0), r1=arm(1), r2=arm(0), r3=arm(1), disagree=int(x != y), union=int(x or y))) + "\n")
    out = root / "agg"
    subprocess.run([sys.executable, str(HERE / "aggregate.py"), "--gen", str(gen), "--panel", str(pan), "--heads", str(heads),
                    "--out", str(out), "--allocs", "0-1", "--boot", "4000"], check=True, capture_output=True)
    return json.loads((out / "metrics.json").read_text()), json.loads((out / "registered_verdict.json").read_text()), \
        [json.loads(l)["metric"] for l in (out / "per_unit.jsonl").read_text().splitlines() if l.strip()]


ok = True
rows = []
OUT = Path(args.out)
for case, ta, tb, exp in (
        ("A", {0: [1, 1, 0, 0], 1: [1, 1, 1, 0]}, {0: [0, 1, 0, 0], 1: [0, 0, 1, 0]}, dict(d=0.375, u=0.625, diff=0.375)),
        ("B", {0: [1, 1, 0, 0], 1: [1, 0, 1, 0]}, {0: [1, 1, 0, 0], 1: [1, 0, 1, 0]}, dict(d=0.0, u=0.5, diff=0.0))):
    m, rv, written = build(OUT / case, ta, tb)
    exp_kill = ["eligible_events"] + (["disagreement_d_upper95"] if exp["d"] == 0 else [])   # 8 events < 100; B: d_upper 0 < 0.15
    true_diff = sum(sum(ta[a]) / 4 - sum(tb[a]) / 4 for a in (0, 1)) / 2
    checks = dict(d=abs(m["disagreement_d"] - exp["d"]) < 1e-9, union=abs(m["union_recovery"] - exp["u"]) < 1e-9,
                  true_diff=abs(true_diff - exp["diff"]) < 1e-9, bound=abs(true_diff) <= m["disagreement_d"] + 1e-9,
                  headroom=abs(m["disagreement_d_upper95_headroom"] - (0.27 - m["disagreement_d_upper95"])) < 1e-9,
                  ci_contains=m["disagreement_d_lower95"] <= m["disagreement_d"] <= m["disagreement_d_upper95"])
    if case == "B":
        checks["upper_zero"] = m["disagreement_d_upper95"] == 0.0
    checks["registered_kill"] = rv["verdict"] == "kill" and sorted(rv["kill_reasons"]) == sorted(exp_kill)
    ok &= all(checks.values())
    rows.append(dict(case=case, expected=exp, true_rec_ta_minus_tb=true_diff, d=m["disagreement_d"],
                     d_ci95=[m["disagreement_d_lower95"], m["disagreement_d_upper95"]],
                     headroom=m["disagreement_d_upper95_headroom"], union=m["union_recovery"],
                     union_ci95=[m["union_recovery_lower95"], m["union_recovery_upper95"]], registered_verdict=rv["verdict"],
                     kill_reasons=rv["kill_reasons"], checks=checks))
    print(json.dumps(rows[-1]), flush=True)
# case C: zero eligible events
m, rv, written = build(OUT / "C", {0: [], 1: []}, {0: [], 1: []}, n_elig=0)
checks = dict(count_zero=m["eligible_events"] == 0, d_undefined=m["disagreement_d"] != m["disagreement_d"],
              no_bound_rows=not any(k.startswith(("disagreement", "union")) for k in written),
              count_row_written="eligible_events" in written,
              registered_kill_alone=rv["verdict"] == "kill" and rv["kill_reasons"] == ["eligible_events"])
ok &= all(checks.values())
rows.append(dict(case="C", expected=dict(eligible_events=0, verdict="kill", kill_reasons=["eligible_events"]),
                 eligible_events=m["eligible_events"], rows_written=written, registered_verdict=rv["verdict"],
                 kill_reasons=rv["kill_reasons"], checks=checks))
print(json.dumps(rows[-1]), flush=True)
(OUT / "known_answer.json").write_text(json.dumps(dict(passed=ok, cases=rows), indent=1))
print("KNOWN_ANSWER_OK" if ok else "KNOWN_ANSWER_FAIL", flush=True)
sys.exit(0 if ok else 1)
