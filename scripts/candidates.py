#!/usr/bin/env python3
"""Assemble a scout batch's candidates for the value gate (no decisions: the PI adopts).

  python scripts/candidates.py <batch>                 candidates.md + keys.md from the scouts' gaps blocks
  python scripts/candidates.py <batch> --add FILE      also take the PI's own sections (`## <source>` + fields)
  python scripts/candidates.py <batch> --claude        candidates_claude.md: what the Claude gate must see

Assemble: every entry of the ```gaps block in <batch>/codex.md, claude.md (the stage-2 answers) and gemini.md when there (a seat
without one is skipped and named), plus --add sections (idea-board claims, graveyard entries), in random order as
`## K<n>` without source or rank; keys.md maps K -> source outside the packet. Refuses to overwrite candidates.md
(a gate may already have read it) unless --force.
--prior: run by scout_batch.sh before a batch (no decision). Earlier batches on the same areas (the same set of
comma-separated area keys in their roles.txt) are found; their adoptions are counted from knowledge/claims.jsonl
(claims whose source / gate names the batch). Prints the dispositions.md files of the last two, which the scouts get
in stage 2; exits 5 when the last two finished batches on these areas adopted nothing and <batch>/areas.md has no
`- New fact:` line (12-14 audit: 97 batches in two days, ~9% adopted, the same areas re-scouted up to 21 times).
--claude: every K section, ids unchanged, for the Claude gate (both gates judge every candidate, blind, in parallel;
PROCESS.md "Value gate"). Prints the ids; none -> no Claude call.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import yaml


def block(text: str, name: str):
    m = list(re.finditer(rf"```{name}\s*\n(.*?)```", text, re.S))
    if not m:
        return None
    try:
        return yaml.safe_load(m[-1].group(1))
    except yaml.YAMLError as e:
        raise SystemExit(f"bad ```{name} block: {e}")


def fields(d: dict) -> str:
    out = []
    for k, v in d.items():
        v = " ".join(str(v).split()) if not isinstance(v, (list, dict)) else yaml.safe_dump(v, default_flow_style=True).strip()
        out.append(f"- {k}: {v}")
    return "\n".join(out)


def assemble(b: Path, add: list[str], force: bool, seed: int | None, repair: bool = False) -> int:
    if (b / "candidates.md").exists() and not force:
        raise SystemExit(f"{b}/candidates.md exists (a gate may have read it); --force to rebuild")
    if add and not repair and not (b / "codex.md").exists():
        raise SystemExit(f"{b}: a new PI candidate needs a completed Codex scout attempt in this batch (PROCESS.md 'PI "
                         "ideas go to the scouts'); --repair for an already-gated candidate")
    items, skipped = [], []
    count = {"codex": 0, "claude": 0, "added": 0}
    seats = ("codex", "claude", *(["gemini"] if (b / "gemini.md").exists() else []))       # Gemini: an optional third scout
    for seat in seats:
        f = b / f"{seat}.md"
        y = block(f.read_text(errors="ignore"), "gaps") if f.exists() else None
        if y is None:
            skipped.append(seat)
            continue
        for i, g in enumerate((y or {}).get("gaps") or [], 1):
            items.append((f"{seat} #{i}", fields(g) if isinstance(g, dict) else str(g)))
            count[seat] = count.get(seat, 0) + 1
    pi = []
    for a in add:
        for sec in re.split(r"(?m)^## ", Path(a).read_text())[1:]:
            head, _, body = sec.partition("\n")
            pi.append((head.strip(), body.strip()))
    items += pi
    count["added"] += len(pi)
    random.Random(seed).shuffle(items)
    cand = [f"# Candidates (batch {b.name}; order random; source hidden)\n"]
    keys = [f"# Keys (batch {b.name}; never in a packet)\n"]
    for k, (src, body) in enumerate(items, 1):
        cand.append(f"## K{k}\n{body}\n")
        keys.append(f"K{k} = {src}")
    (b / "candidates.md").write_text("\n".join(cand))
    (b / "keys.md").write_text("\n".join(keys) + "\n")
    status = {s: ("failed" if (b / f"{s}.FAILED").exists() else "missing" if s in skipped
                  else "completed" if count.get(s) else "completed_empty") for s in seats}
    (b / "counts.json").write_text(json.dumps({**count, "status": status, "kind": "repair" if repair else "new"}) + "\n")
    print(f"{len(items)} candidates -> {b}/candidates.md, keys.md" + (f"; no gaps block: {', '.join(skipped)}" if skipped else ""))
    return 0


def claude_subset(b: Path) -> int:
    """Every candidate (user 12-14: a Codex REJECT used to end a candidate without the Claude gate, which rated 41 of
    103 Codex REJECTs PASS / PARK / MERGE where both judged). Both gates judge all, blind, in parallel."""
    secs = {m.group(1): m.group(0) for m in re.finditer(r"(?ms)^## (K\d+)\n.*?(?=^## K\d+\n|\Z)",
                                                          (b / "candidates.md").read_text())}
    ids = list(secs)
    if not ids:
        print("none: no Claude gate call")
        return 0
    (b / "candidates_claude.md").write_text(f"# Candidates (batch {b.name}; order random; source hidden)\n\n"
                                            + "\n".join(secs[i].rstrip() + "\n" for i in ids))
    print(f"{len(ids)} for the Claude gate: {' '.join(ids)} -> {b}/candidates_claude.md")
    return 0


def area_keys(a: str) -> frozenset:
    return frozenset(x.strip().lower() for x in re.split(r"[,;]", a) if x.strip() and not x.strip().startswith("#"))


def prior(b: Path, areas: str, root: Path = Path(".")) -> int:
    """The dispositions of the last two earlier batches on the same question: of the same plan goal when the batch names its plan step
    (261220-0811: two batches of one goal with other topic words started blind to each other; plan.py search_stop is the only stop then),
    else of the same areas."""
    import plan
    goal = plan.goal_of(b / "areas.md")
    if goal:
        same = [r.parent for r in sorted((root / "scouts").glob("*/dispositions.md"))
                if r.parent.resolve() != b.resolve() and plan.goal_of(r.parent / "areas.md") == goal]
        for d in same[-2:]:
            print(d / "dispositions.md")
        return 0
    keys = area_keys(areas)
    if not keys:
        return 0
    claims = (root / "knowledge" / "claims.jsonl")
    ctext = claims.read_text(errors="ignore") if claims.exists() else ""
    same = []
    for r in sorted((root / "scouts").glob("*/roles.txt")):
        d = r.parent
        if d.resolve() == b.resolve() or not (d / "dispositions.md").exists():
            continue
        m = re.search(r"areas:\s*(.*)", r.read_text(errors="ignore").splitlines()[0] if r.read_text(errors="ignore") else "")
        if m and area_keys(m.group(1)) == keys:
            same.append(d)
    last = same[-2:]
    for d in last:
        print(d / "dispositions.md")
    dry = len(last) == 2 and all(not re.search(rf"scouts/{re.escape(d.name)}\b", ctext) for d in last)
    am = b / "areas.md"
    if dry and not re.search(r"(?m)^\s*-\s*New fact:", am.read_text(errors="ignore") if am.exists() else ""):
        print(f"STOP: the last two batches on '{','.join(sorted(keys))}' ({', '.join(d.name for d in last)}) adopted "
              f"nothing: write the measured fact or result that is new since then as a `- New fact:` line in {am}, "
              "or name other areas", file=sys.stderr)
        return 5
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("batch")
    ap.add_argument("--add", action="append", default=[])
    ap.add_argument("--claude", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--repair", action="store_true", help="--add of already-gated candidates (no Codex attempt needed)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--prior", metavar="AREAS", help="earlier batches on these areas (scout_batch.sh)")
    a = ap.parse_args(argv)
    b = Path(a.batch)
    if a.prior is not None:
        return prior(b, a.prior)
    return claude_subset(b) if a.claude else assemble(b, a.add, a.force, a.seed, a.repair)


if __name__ == "__main__":
    sys.exit(main())
