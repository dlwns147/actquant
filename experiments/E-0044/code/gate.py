"""E-0044 smoke gate (login node, light): score.py on results/smoke must show a value on every win / kill row and no
problems, prereg.lock must match, the FP16 sanity must have 0 divergence events and the r0 replay must reproduce the
generated token on every smoke event (>= 0.99). Writes results/smoke/gate.json + score_out.txt, appends to smoke.md.
Exit 0 = pass (the full run may start), 1 = fail.
    python3 experiments/E-0044/code/gate.py   (from the project root)"""
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

X = Path("experiments/E-0044")
S = X / "results" / "smoke"
out = subprocess.run([sys.executable, "scripts/score.py", str(X), "--results", "results/smoke"], capture_output=True, text=True)
(S / "score_out.txt").write_text(out.stdout + out.stderr)
sc = json.loads(out.stdout)
m = json.loads((S / "metrics.json").read_text())
fp = json.loads((X / "results" / "heads" / "fp16_sanity_summary.json").read_text())
# exec_8 (launch_2.md issue 3): ONE documented hash command (code/ files, __pycache__ excluded), the same in smoke.sh,
# launch.sh and full.sh; the smoke records it at its start and the gate requires the tree to be unchanged since then.
HASH_CMD = "find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum"
code_hash = subprocess.run(HASH_CMD, shell=True, cwd=X, capture_output=True, text=True).stdout.split()[0]
smoke_hash = (S / "smoke_code_hash.txt").read_text().split()[0] if (S / "smoke_code_hash.txt").exists() else None
lock = (X / "prereg.lock").read_text().split()[0]
pre = hashlib.sha256((X / "prereg.md").read_bytes()).hexdigest()
# exec_7 (launch_1.md): what score.py does with the SAME rows on the full-results path (scratch copy, deleted below).
# Informational: score.py flags one-unit aggregate rows there (promote / kill -> invalid); see report.md Problems.
tmp = S / "_fullpath_tmp"
shutil.rmtree(tmp, ignore_errors=True)
(tmp / "results").mkdir(parents=True)
for f in ("prereg.md", "prereg.lock"):
    shutil.copy(X / f, tmp / f)
shutil.copy(S / "per_unit.jsonl", tmp / "results" / "per_unit.jsonl")
fo = subprocess.run([sys.executable, "scripts/score.py", str(tmp)], capture_output=True, text=True)
shutil.rmtree(tmp)
fsc = json.loads(fo.stdout)
fullpath = dict(verdict=fsc["verdict"], problems=fsc["problems"], units_short=fsc["units_short"],
                statuses={f"{c['role']} {c['metric']}": c["status"] for c in fsc["checks"]})
rv = json.loads((S / "registered_verdict.json").read_text())
rows = [dict(role=c["role"], metric=c["metric"], value=c.get("value"), status=c.get("status")) for c in sc["checks"]]
fails = []
if sc.get("problems"):
    fails.append(f"problems {sc['problems']}")
fails += [f"no value: {r['role']} {r['metric']}" for r in rows if r["value"] is None]
if smoke_hash != code_hash:
    fails.append(f"code changed since the smoke started: smoke {smoke_hash} now {code_hash}")
if lock != pre:
    fails.append("prereg.lock mismatch")
if fp["divergence_events"] != 0:
    fails.append(f"fp16 sanity: {fp['divergence_events']} divergence events")
if not (m.get("n_panel") or 0) >= 1:
    fails.append("no smoke panel event")
elif not m["r0_reproduces_rate"] >= 0.99:
    fails.append(f"r0 reproduces {m['r0_reproduces_rate']}")
g = dict(time=datetime.datetime.now().isoformat(timespec="seconds"), passed=not fails, fails=fails, code_hash=code_hash, smoke_code_hash=smoke_hash, hash_cmd=HASH_CMD,
         verdict=sc.get("verdict"), rows=rows, fp16=dict(n=fp["n"], events=fp["divergence_events"], backend=fp.get("backend")),
         r0_reproduces_rate=m.get("r0_reproduces_rate"), n_panel=m.get("n_panel"),
         score_py_full_results_path=fullpath, registered_verdict=dict(verdict=rv["verdict"], kill_reasons=rv["kill_reasons"]))
(S / "gate.json").write_text(json.dumps(g, indent=1))
with open(S / "smoke.md", "a") as f:
    f.write(f"\n## gs15 / tf5 smoke gate (code/gate.py, {g['time']})\n- passed: **{g['passed']}** {fails}\n"
            f"- code hash {code_hash} (smoke start {smoke_hash}; `{HASH_CMD}` inside experiments/E-0044)\n- FP16 sanity: {fp['divergence_events']} events / {fp['n']} prompts (expected 0, exact); "
            f"backend {fp.get('backend')}\n- r0 reproduces: {m.get('r0_reproduces_rate')} on {m.get('n_panel')} smoke events "
            f"(threshold >= 0.99)\n- score.py verdict {sc.get('verdict')}, problems {sc.get('problems')}\n")
    for r in rows:
        f.write(f"  - {r['role']} {r['metric']}: {r['value']} ({r['status']})\n")
    f.write(f"- same rows through score.py's FULL-results path (scratch copy as results/, deleted): verdict "
            f"{fullpath['verdict']}, {len(fullpath['problems'])} problems ({fullpath['problems'][:1]} ...), "
            f"short {fullpath['units_short']}\n- prereg rows applied as written (code/aggregate.py -> "
            f"registered_verdict.json): {rv['verdict']} {rv['kill_reasons']}\n")
print(json.dumps(g))
sys.exit(0 if g["passed"] else 1)
