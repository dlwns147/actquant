#!/usr/bin/env python3
"""Whole active directives for a role (no decision: extraction only).

  python3 scripts/directives.py <scope> [<scope> ...] [--file process/directives.md] [--readings]
  python3 scripts/directives.py --check <old> <new>   (a tidy kept every entry line; exit 1 names the lost ones)
  python3 scripts/directives.py --check-memory <old> <new>   (the same for process/memory.md: every "- " line kept)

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


# What the Resume shows (hooks/session-start.sh): a tidy must leave the active part within it. This is the only size
# limit (user 12-18: files have no caps; what is read at every start must be whole and tidy).
DIRECTIVES_SHOWN, MEMORY_SHOWN = 2300, 1500


def _lost(old: str, new: str, prefix: str) -> list[str]:
    lines = [ln.rstrip() for ln in new.splitlines()]
    return [f"lost: {ln.strip()[:100]}" for ln in old.splitlines() if ln.startswith(prefix) and ln.strip() != "-"
            and not any(n == ln.rstrip() or n.startswith(ln.rstrip() + " ") for n in lines)]


def check(old: str, new: str) -> list[str]:
    """Problems of a tidied directives file: an entry line (`- D-...`) of the old file missing from the new one (an
    entry keeps its exact text, in Active or in Retired with a suffix), a lost `## Active`, or Active entries that
    still do not fit what the Resume shows."""
    bad = _lost(old, new, "- D-")
    if "## Active" not in new:
        bad.append("no ## Active section")
    n = sum(len("\n".join(e)) + 1 for e in entries(new))
    if n > DIRECTIVES_SHOWN:
        bad.append(f"Active entries still {n} chars (the Resume shows {DIRECTIVES_SHOWN})")
    return bad


def check_memory(old: str, new: str) -> list[str]:
    """Problems of a tidied memory file: a `- ` line of the old file missing from the new one (kept verbatim, in the
    list or under `## Archive` with a suffix), or a list the Resume still cannot show whole."""
    bad = _lost(old, new, "- ")
    n = sum(len(ln) + 1 for ln in new.split("## Archive")[0].splitlines() if ln.startswith("- "))
    if n > MEMORY_SHOWN:
        bad.append(f"memory list still {n} chars (the Resume shows {MEMORY_SHOWN})")
    return bad


def main(argv=None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] in (["--check"], ["--check-memory"]):
        f = check if argv[0] == "--check" else check_memory
        bad = f(Path(argv[1]).read_text(errors="replace"), Path(argv[2]).read_text(errors="replace"))
        print("\n".join(bad) or "ok: every entry kept, the active part fits the Resume")
        return 1 if bad else 0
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
