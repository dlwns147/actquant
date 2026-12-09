"""E-0056 smoke gate (CPU): collects every smoke check into results/smoke/gate.json (read by code/launch.sh).
    python3 -u gate.py --smoke_hash <hash printed at smoke start>
passed = FP16 sanity 0/20 events; freshness scan 0 overlap; r0 reproduces the generated token on >= 99% of the smoke events;
qkS with every head selected == full_qk (same argmax, same recovery, logits bit-identical) on every smoke event (5);
re-quantized scaled FP16 W_q/W_k == model weights (max |diff| 0) for every smoke allocation; known-answer fixtures ok; replay_status fixtures (exec_2) ok;
score.py on results/smoke: no problems, lock_ok, a value on every win / kill row; the tree hash now == the smoke's."""
import argparse
import sys
import json
import subprocess
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--smoke_hash", required=True)
args = ap.parse_args()
E = Path("/SSD/actquant_rloop/work/rloop/experiments/E-0056")
R, S = E / "results", E / "results" / "smoke"
code_hash = subprocess.run("find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum | cut -d' ' -f1",
                           shell=True, cwd=E, capture_output=True, text=True).stdout.strip()
ev = [json.loads(l) for f in sorted((S / "raw" / "arms").glob("arms_*.jsonl")) for l in f.read_text().splitlines() if l.strip()]
envs = [json.loads(f.read_text()) for f in sorted((S / "raw" / "arms").glob("arms_*.env.json"))]
fp16 = json.loads((R / "heads" / "fp16_sanity_summary.json").read_text())
scan = json.loads((R / "prompt_scan.json").read_text())
sys.path.insert(0, str(E / "code"))
import common as C  # noqa: E402
rsf = C.replay_status_fixtures()
ka = json.loads((S / "known_answer" / "known_answer.json").read_text())
sc = json.loads(subprocess.run(["python3", "scripts/score.py", "experiments/E-0056", "--results", "results/smoke"],
                               cwd=E.parent.parent, capture_output=True, text=True).stdout)
(S / "score_smoke.json").write_text(json.dumps(sc, indent=1))
checks = dict(
    fp16_sanity=dict(expected=0, actual=fp16["divergence_events"], ok=fp16["divergence_events"] == 0),
    freshness=dict(expected=0, hash_overlap=scan["hash_overlap"], key_overlap=scan["key_overlap"], ok=scan["pass_"]),
    r0_reproduces=dict(expected=">= 0.99", actual=sum(e["r0_reproduces"] for e in ev) / len(ev), n=len(ev),
                       ok=sum(e["r0_reproduces"] for e in ev) / len(ev) >= 0.99),
    qkS_all_equals_full_qk=dict(expected="5/5 identical", actual=f"{sum(e['qkS_all_equals_full_qk'] for e in ev)}/{len(ev)}",
                                max_abs_logit_diff=max(e["qkS_all_vs_full_qk_max_abs_logit_diff"] for e in ev),
                                ok=len(ev) >= 5 and all(e["qkS_all_equals_full_qk"] for e in ev)),
    scaled_basis=dict(expected=0.0, actual=max(x["verify_scaled_max_abs_diff"] for x in envs),
                      ok=all(x["verify_scaled_max_abs_diff"] == 0.0 for x in envs)),
    known_answer=dict(ok=ka["all_ok"]),
    replay_status_fixtures=dict(n=len(rsf), failed=[x for x in rsf if not x["ok"]], ok=all(x["ok"] for x in rsf)),
    score_py=dict(problems=sc["problems"], lock_ok=sc["lock_ok"], values=[c["value"] for c in sc["checks"]],
                  ok=not sc["problems"] and sc["lock_ok"] and all(c["value"] is not None for c in sc["checks"])),
    tree=dict(smoke_hash=args.smoke_hash, code_hash=code_hash, ok=args.smoke_hash == code_hash))
gate = dict(passed=all(c["ok"] for c in checks.values()), code_hash=code_hash, smoke_code_hash=args.smoke_hash,
            checks=checks, full_qk_smoke=sum(e["arms"]["full_qk"]["recovered"] for e in ev) / len(ev),
            r2_rebuild_smoke=sum(e["arms"]["r2_rebuild"]["recovered"] for e in ev) / len(ev))
(S / "gate.json").write_text(json.dumps(gate, indent=1))
print(json.dumps(dict(passed=gate["passed"], **{k: v["ok"] for k, v in checks.items()})))
