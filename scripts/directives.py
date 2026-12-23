#!/usr/bin/env python3
"""Whole active directives for a role (no decision: extraction only).

  python3 scripts/directives.py <scope> [<scope> ...] [--file process/directives.md] [--readings]

Prints every entry under `## Active` whose scope field (`- D-n · date · scope · ...`) is one of the scopes or `all`
(the scope `every` prints every Active entry),
with its continuation lines (indented lines under the entry). `PI reading:` lines are left out unless --readings.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def entries(text: str) -> list[list[str]]:
    act = text.split("## Retired")[0]
    out: list[list[str]] = []
    for ln in act.splitlines():
        if ln.startswith("- "):
            out.append([ln])
        elif out and ln.strip() and (ln.startswith(" ") or ln.startswith("\t")):
            out[-1].append(ln)
        elif not ln.strip() and out:
            continue
        elif ln.startswith("#") or ln.startswith(">"):
            continue
    return out


def scope_of(first: str) -> str:
    parts = [p.strip() for p in first[2:].split("·")]
    return parts[2].lower() if len(parts) >= 3 else "all"


def main(argv=None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("scopes", nargs="+")
    ap.add_argument("--file", default="process/directives.md")
    ap.add_argument("--readings", action="store_true")
    a = ap.parse_args(argv)
    f = Path(a.file)
    if not f.exists():
        return 0
    want = {s.lower() for s in a.scopes} | {"all"}
    every = "every" in want                            # every Active entry, whatever its scope (derivation packets)
    for e in entries(f.read_text(encoding="utf-8", errors="replace")):
        sc = set(re.split(r"[ ,/+]+", scope_of(e[0])))
        if every or sc & want:
            print("\n".join(ln for ln in e if a.readings or "PI reading" not in ln))
    return 0


if __name__ == "__main__":
    sys.exit(main())
