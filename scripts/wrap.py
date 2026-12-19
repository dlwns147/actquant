#!/usr/bin/env python3
"""The records of one wake in one call: Now lines, decision rows, commit, push, and what the GPU checker says needs an act.
Decides nothing. Run from the project root, once per wake, in the same message as the starts and the re-arm.

  python3 scripts/wrap.py [-m "commit message"] <<'E'
  - Running: E-0007 p3 on gs1 until 14:30, then its reading      replaces the Now line with this label (its continuation lines too)
  - Watch note:                                                   an empty text removes the line
  {"id": "D-0031", "decision": "...", "codex": "..."}             appended to decisions.jsonl
  E

A label is the text before the first colon; the start of a longer one is enough when only one line fits. A new label is added
at the end of Now. Any bad line -> nothing is written (12-20: Now was edited 150 times in 12 h by three PIs, commits came as calls of their own).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ACT = re.compile(r"^(idle |\d+ idle lane|BLOCKED|NO GPU PROBE|GPU PROBE FAILED|FOLLOW-UP|PLAN DUE|THEORY STOP|ASK THE USER|RESULT .*(OVERDUE|no eta))|WAITING")


def label(s: str) -> str:
    m = re.match(r"- \**([^:]{1,80}?)\**\s*:", s)
    return re.sub(r"\s+", " ", m.group(1)).strip().lower() if m else ""


def blocks(lines: list) -> list:
    """Top-level bullets with their continuation lines; other lines stand alone."""
    out = []
    for ln in lines:
        if out and not ln.startswith("- ") and out[-1][0].startswith("- ") and ln[:1] in (" ", "\t"):
            out[-1].append(ln)
        else:
            out.append([ln])
    return out


def edit(text: str, new: list) -> str:
    m = re.search(r"^## Now\b[^\n]*\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not m:
        raise ValueError("RESEARCH.md has no `## Now`")
    body = m.group(1)
    tail = body[len(body.rstrip("\n")):] or "\n"
    bl = blocks(body.rstrip("\n").splitlines())
    for b in new:
        k = label(b[0])
        hit = [i for i, x in enumerate(bl) if label(x[0]) == k] or [i for i, x in enumerate(bl) if label(x[0]).startswith(k)]
        if len(hit) > 1:
            raise ValueError(f"{len(hit)} Now lines fit the label {k!r}: write it longer")
        empty = len(b) == 1 and not b[0].split(":", 1)[1].strip(" *")
        if empty and not hit:
            raise ValueError(f"no Now line {k!r} to remove")
        if hit:
            bl[hit[0]:hit[0] + 1] = [] if empty else [b]
        else:
            bl.append(b)
    return text[:m.start(1)] + "\n".join(ln for b in bl for ln in b) + tail + text[m.end(1):]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", default="")
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args(argv)
    now, rows = [], []
    try:
        for b in blocks([ln.rstrip() for ln in ("" if sys.stdin.isatty() else sys.stdin.read()).splitlines() if ln.strip()]):
            if b[0].startswith("{"):
                if not (json.loads(b[0]).get("id")):
                    raise ValueError("a decision row without id")
                rows.append(b[0])
            elif label(b[0]):
                now.append(b)
            else:
                raise ValueError(f"neither `- Label: text` nor a JSON row: {b[0][:80]}")
        r = Path("RESEARCH.md")
        text = edit(r.read_text(encoding="utf-8"), now) if now else ""
        dec = next((p for p in (Path("decisions.jsonl"), Path("knowledge/decisions.jsonl")) if p.exists()), Path("decisions.jsonl"))
        old = dec.read_text(encoding="utf-8") if dec.exists() else ""
        ids = [str(json.loads(x)["id"]) for x in rows]
        dup = [i for i in ids if ids.count(i) > 1 or re.search(rf'"id"\s*:\s*"{re.escape(i)}"', old)]
        if dup:
            raise ValueError(f"decision id {dup[0]} is given twice or exists already in {dec}")
    except (OSError, ValueError) as e:
        print(f"wrap.py: nothing written: {e}", file=sys.stderr)
        return 1
    if now:
        tmp = r.with_name(f".RESEARCH.{os.getpid()}.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, r)
    if rows:
        with open(dec, "a", encoding="utf-8") as fh:
            fh.write(("" if not old or old.endswith("\n") else "\n") + "\n".join(rows) + "\n")
    print(f"Now: {len(now)} line(s); decisions: {len(rows)}")
    bad = 0
    g = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True, timeout=100)
    if g("rev-parse", "--git-dir").returncode == 0:
        ad = g("add", "-A", ".")
        if ad.returncode:
            print(f"GIT ADD FAILED: {ad.stderr.strip()[:300]}")
            bad = 1
        if g("diff", "--cached", "--quiet").returncode:
            c = g("commit", "-qm", a.m or f"records {time.strftime('%Y-%m-%d %H:%M')}")
            bad = bad or c.returncode
            print("committed" if c.returncode == 0 else f"COMMIT FAILED: {(c.stderr or c.stdout).strip()[:300]}")
        ahead = g("rev-list", "--count", "@{u}..HEAD").stdout.strip()
        if ahead.isdigit() and int(ahead) > 5:
            print(f"PUSH BEHIND: {ahead} commits are not on the remote -> run `git push` once and read why")
        if not a.no_push and ahead not in ("", "0"):           # in the background: a slow remote never holds a wake
            subprocess.Popen(["timeout", "120", "git", "push", "-q"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        p = subprocess.run([sys.executable, str(Path(__file__).with_name("watch.py")), "--lanes"], capture_output=True, text=True, timeout=200)
        ls = [x for x in p.stdout.splitlines() if ACT.search(x)]
        if p.returncode and not ls:
            ls = [f"GPU CHECKER FAILED: {(p.stderr.strip().splitlines() or ['no output'])[-1][:300]}"]
        print("\n".join(x[:400] for x in ls[:15]) or "GPU checker: nothing to act on")
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"GPU checker not read: {e}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
