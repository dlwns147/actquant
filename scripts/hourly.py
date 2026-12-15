#!/usr/bin/env python3
"""The hourly check's facts in one block (no decision, no side effect beyond what the collectors already do).

  python3 scripts/hourly.py        (from the project root)

Runs the existing collectors, each with a timeout, and prints one labelled section per part, so the PI reads the
whole check in one call and then acts (PROCESS.md "Hourly check"; user 12-15: every PI call re-reads its whole
context, and checks took 6-18 calls). A part that fails or times out prints `UNKNOWN` with the reason: a missing
fact is never shown as a healthy one. One side effect: it runs this site's own cleanup script (process/site_cleanup.
<site>.sh, else process/site_cleanup.sh; the project's list of its temporary files, caches and closed experiments'
copies; user 12-15: every check deletes temp files), printing what was freed. Other maintenance (kit pull and upgrade,
history.py, commit / push, dtidy) stays the PI's own explicit command.
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAXL = 25            # lines per part: the block stays small in the PI context


def run(label: str, cmd: list, timeout: int) -> None:
    t = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + (r.stderr if r.returncode else "")).strip()
        state = "" if r.returncode == 0 else f" rc {r.returncode}"
        if r.returncode and not out:
            out = "UNKNOWN: failed with no output"
    except subprocess.TimeoutExpired:
        out, state = f"UNKNOWN: timed out after {timeout} s", " timeout"
    except OSError as e:
        out, state = f"UNKNOWN: {e}", " error"
    print(f"=== {label} ({time.time() - t:.0f} s{state}) ===")
    lines = (out or "(nothing)").splitlines()
    print("\n".join(lines[:MAXL]) + (f"\n... {len(lines) - MAXL} more lines: run `{' '.join(cmd[1:] if cmd[0] == sys.executable else cmd)}`"
                                    if len(lines) > MAXL else ""))


def section(path: str, names: tuple) -> str:
    p = Path(path)
    if not p.exists():
        return f"UNKNOWN: no {path}"
    text = p.read_text(errors="replace")
    out = []
    for n in names:
        m = re.search(rf"^## {n}\b.*?(?=^## |\Z)", text, re.M | re.S)
        out.append(m.group(0).rstrip() if m else f"## {n}: missing")
    return "\n".join(out)


def cleanup_script() -> str:
    """This site's cleanup script: site_cleanup.<block name>.sh, site_cleanup.<host>.sh, else site_cleanup.sh."""
    names = []
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("kit_sites", HERE / "sites.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        k, _ = m.mine()
        names = ([k[0]] if k and k[0] != "CLAUDE.md" else []) + [m.name()]
    except Exception:                                  # noqa: BLE001
        pass
    for f in [f"process/site_cleanup.{n}.sh" for n in names] + ["process/site_cleanup.sh"]:
        if Path(f).exists():
            return f
    return ""


def main() -> int:
    if not Path("CHARTER.md").exists():
        print("hourly.py: run it from the project root (no CHARTER.md here)")
        return 1
    py = sys.executable
    run("GPU checker, CHECKERS, results, follow-ups (watch.py --lanes)", [py, str(HERE / "watch.py"), "--lanes"], 240)
    run("call slots (slots.py status)", [py, str(HERE / "slots.py"), "status"], 60)
    run("kit issues (issue.py list)", [py, str(HERE / "issue.py"), "list"], 90)
    run("Claude spend, last 24 h (cost.py)", [py, str(HERE / "cost.py"), "--hours", "24"], 180)
    cl = cleanup_script()
    if cl and "unused.py" not in Path(cl).read_text(errors="replace"):
        print(f"=== temp files ===\nNOT RUN: {cl} deletes without the in-use check -> route every delete through "
              "scripts/unused.py (gone / rgone in templates/site_cleanup.example.sh), then it runs here every hour")
    elif cl:
        run(f"temp files deleted ({cl})", ["bash", cl], 600)
    else:
        print("=== temp files ===\nNO CLEANUP SCRIPT: write process/site_cleanup.sh from "
              "<template clone>/templates/site_cleanup.example.sh (PROCESS.md 'Hourly check', Storage)")
    run("storage (df)", ["df", "-h", "--output=pcent,avail,target", "."], 30)
    tidy = Path("process/tidy/check.txt")
    if tidy.exists():
        print(f"=== last dtidy ({(time.time() - tidy.stat().st_mtime) / 3600:.1f} h ago) ===")
        print(tidy.read_text(errors="replace").strip() or "(empty: still running?)")
    print("=== RESEARCH.md Now and Queue ===")
    print(section("RESEARCH.md", ("Now", "Queue")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
