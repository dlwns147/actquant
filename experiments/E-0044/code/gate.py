"""E-0044 smoke gate (login node, light): score.py on results/smoke must show a value on every win / kill row and no
problems, prereg.lock must match, the FP16 sanity must have 0 divergence events and the r0 replay must reproduce the
generated token on every smoke event (>= 0.99). Writes results/smoke/gate.json + score_out.txt, appends to smoke.md.
Exit 0 = pass (the full run may start), 1 = fail.
    python3 experiments/E-0044/code/gate.py   (from the project root)"""
import datetime
import hashlib
import json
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
code_hash = subprocess.run("find code -type f | sort | xargs sha256sum | sha256sum", shell=True,
                           cwd=X, capture_output=True, text=True).stdout.split()[0]
lock = (X / "prereg.lock").read_text().split()[0]
pre = hashlib.sha256((X / "prereg.md").read_bytes()).hexdigest()
rows = [dict(role=c["role"], metric=c["metric"], value=c.get("value"), status=c.get("status")) for c in sc["checks"]]
fails = []
if sc.get("problems"):
    fails.append(f"problems {sc['problems']}")
fails += [f"no value: {r['role']} {r['metric']}" for r in rows if r["value"] is None]
if lock != pre:
    fails.append("prereg.lock mismatch")
if fp["divergence_events"] != 0:
    fails.append(f"fp16 sanity: {fp['divergence_events']} divergence events")
if not (m.get("n_panel") or 0) >= 1:
    fails.append("no smoke panel event")
elif not m["r0_reproduces_rate"] >= 0.99:
    fails.append(f"r0 reproduces {m['r0_reproduces_rate']}")
g = dict(time=datetime.datetime.now().isoformat(timespec="seconds"), passed=not fails, fails=fails, code_hash=code_hash,
         verdict=sc.get("verdict"), rows=rows, fp16=dict(n=fp["n"], events=fp["divergence_events"], backend=fp.get("backend")),
         r0_reproduces_rate=m.get("r0_reproduces_rate"), n_panel=m.get("n_panel"))
(S / "gate.json").write_text(json.dumps(g, indent=1))
with open(S / "smoke.md", "a") as f:
    f.write(f"\n## gs15 / tf5 smoke gate (code/gate.py, {g['time']})\n- passed: **{g['passed']}** {fails}\n"
            f"- code hash {code_hash}\n- FP16 sanity: {fp['divergence_events']} events / {fp['n']} prompts (expected 0, exact); "
            f"backend {fp.get('backend')}\n- r0 reproduces: {m.get('r0_reproduces_rate')} on {m.get('n_panel')} smoke events "
            f"(threshold >= 0.99)\n- score.py verdict {sc.get('verdict')}, problems {sc.get('problems')}\n")
    for r in rows:
        f.write(f"  - {r['role']} {r['metric']}: {r['value']} ({r['status']})\n")
print(json.dumps(g))
sys.exit(0 if g["passed"] else 1)
