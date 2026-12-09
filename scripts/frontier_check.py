#!/usr/bin/env python3
"""Is process/frontier.md usable? (no decisions: it checks the file, the PI refreshes it)

  python3 scripts/frontier_check.py [--max-days 14]
exit 0 and prints "frontier ok: refreshed <date>, <n> method rows"; exit 4 with the reason when the file is missing,
its "Refreshed:" line has no date, the date is older than --max-days (default 14), or no table row names a method.
"""
import argparse, datetime as dt, re, sys
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--max-days", type=int, default=14); ap.add_argument("--file", default="process/frontier.md")
a = ap.parse_args()
p = Path(a.file)
if not p.exists() or not p.read_text(errors="ignore").strip():
    print(f"{p} is missing: run the frontier-mode literature reader (PROCESS.md step 1)"); sys.exit(4)
t = p.read_text(errors="ignore")
m = re.search(r"Refreshed:\s*(\d{4}-\d{2}-\d{2})", t)
if not m:
    print(f"{p}: no 'Refreshed: YYYY-MM-DD' date (template not filled)"); sys.exit(4)
age = (dt.date.today() - dt.date.fromisoformat(m.group(1))).days
if age > a.max_days:
    print(f"{p}: refreshed {m.group(1)}, {age} days ago (> {a.max_days}): refresh it"); sys.exit(4)
rows = [r for r in t.splitlines() if re.match(r"\|\s*\d+[^|]*\|\s*[^|\s]", r)]
if not rows:
    print(f"{p}: no filled method / account row"); sys.exit(4)
print(f"frontier ok: refreshed {m.group(1)}, {len(rows)} rows")
