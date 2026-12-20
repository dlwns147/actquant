#!/usr/bin/env python3
"""What was tried, failed or rejected, nearest to a packet's subject first (no decision: extraction only).

  python3 scripts/tried.py <packet folder>      writes <packet>/tried.md

kit.sh runs it for every packet whose prompt names `tried.md` (plans and their referee, the second stage of scouts and idea
authors, design proposals). The subject is the packet's own goal, request or scope file, never the PI's draft.
Sources: the options the user rejected (process/directives.md, goal_card.md `Dropped`), knowledge/graveyard.jsonl, derivations
that ended without a design, outcomes that missed or did not pass (in between, unresolved, diverged), remedies an idea cycle's selection excluded or left out (untested: eligible again)."""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from directives import entries  # noqa: E402
from candidates import block  # noqa: E402

SUBJECT = ("goal_card.md", "goal.md", "question.md", "request.md", "areas.md", "topic.txt", "evidence.md", "task.md")
MISSED = re.compile(r"kill|reject|fail|miss|refut|no reversal|does not|dead", re.I)
OPEN = re.compile(r"in between|inconclusive|unresolved|stopp|abandon|diverg|not adopted|not pursued", re.I)     # a test that did not pass either
NOREPEAT = re.compile(r"diverg|not to be repeated|do not repeat|worse than (zero|the rival|baseline|uniform)", re.I)


def terms(s: str) -> set:
    return {w for w in re.findall(r"[a-z][a-z0-9_-]{2,}|[가-힣]{2,}", s.lower())}


def rows(f: Path) -> list:
    out = {}
    for i, ln in enumerate(f.read_text(errors="replace").splitlines() if f.is_file() else []):
        try:
            x = json.loads(ln)
        except ValueError:
            continue
        if isinstance(x, dict):
            k = str(x.get("id") or i)
            out[k] = {**out.pop(k, {}), **{a: b for a, b in x.items() if b not in (None, "", [])}}      # a later row of an id completes it
    return list(out.values())


def first(x: dict, *keys) -> str:
    return next((" ".join(str(x[k]).split()) for k in keys if x.get(k)), "")


def cut(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " ..."


def near(items: list, want: set, room: int) -> tuple:
    """The lines that share the subject's rarer words, best first, up to `room` characters; (lines, how many left out)."""
    df = Counter(w for s in items for w in terms(s))
    def score(i):
        t = terms(items[i])
        return sum(math.log(1 + len(items) / df[w]) for w in t & want) / math.sqrt(len(t) + 10) + 0.6 * i / len(items)     # newer first when equal
    out, used = [], 0
    for i in sorted(range(len(items)), key=score, reverse=True):
        if used + len(items[i]) > room:
            break
        out.append(items[i]); used += len(items[i])
    return out, len(items) - len(out)


def text(packet: Path, root: Path = Path(".")) -> str:
    subject = "\n".join((packet / n).read_text(errors="replace") for n in SUBJECT if (packet / n).is_file())
    if not subject and (root / "CHARTER.md").is_file():
        subject = (root / "CHARTER.md").read_text(errors="replace")
    subject = re.sub(r"(?m)^(Root folder|Plan due because|Idea cycle|Theory stop):.*$|\(its text and criterion[^)]*\)", "", subject)
    want, K = terms(subject), root / "knowledge"
    no = [cut(" ".join(" ".join(e).split()), 500) for e in entries((root / "process/directives.md").read_text(errors="replace"))
          if "rejected:" in " ".join(e)] if (root / "process/directives.md").is_file() else []
    if (root / "process/goal_card.md").is_file() and not (packet / "goal_card.md").is_file():
        no += [cut(" ".join(s.split()), 900) for s in re.findall(r"^- Dropped:.*$", (root / "process/goal_card.md").read_text(errors="replace"), re.M)]
    dead = [f"- {x.get('id', '?')}: {cut(first(x, 'summary', 'title', 'what', 'claim'), 220)} | failed: {cut(first(x, 'reason', 'why', 'why_dead'), 300)}"
            + (f" | open again if: {cut(first(x, 'revive_if'), 200)}" if x.get("revive_if") else "") for x in rows(K / "graveyard.jsonl")]
    der = [f"- {x['id']}: {cut(first(x, 'statement', 'claim', 'component'), 320)} | {cut(first(x, 'verdict', 'status'), 60)}; design: {cut(first(x, 'design') or 'none', 140)}"
           for x in rows(K / "derivations.jsonl") if x.get("id") and (x.get("verdict") or x.get("status")) and re.match(r"\W*(none|unsupported|$)", str(x.get("design", "")).lower())]
    bad = [f"- {x.get('exp', '?')}{' ' + str(x['probe']) if x.get('probe') else ''}: {cut(first(x, 'computed_verdict', 'outcome', 'result'), 120)} | "
           f"{cut(first(x, 'finding', 'note'), 320)}" for x in rows(K / "outcomes.jsonl")
           if first(x, "finding", "note") and (MISSED.search(v := " ".join(str(x.get(k, "")) for k in ("outcome", "computed_verdict", "verdict", "result")))
                                               or OPEN.search(v) or NOREPEAT.search(first(x, "finding", "note")))]   # E-0098 'in between', diverged (261220-0757)
    disp = [cut(" ".join(e.split()), 600) for e in re.findall(r"^- .*(?:\n(?!- ).+)*", (root / "process/disputes.md").read_text(errors="replace"), re.M)
            if re.search(r"status:\s*open", e)] if (root / "process/disputes.md").is_file() else []
    unrun = []                                                       # remedies a selection excluded or left out: never tested
    for sf in sorted((root / "process/ideas").glob("*/select.md")) if (root / "process/ideas").is_dir() else []:
        try:
            p = block(sf.read_text(errors="replace"), "selection") or {}
            who = json.loads((sf.parent / "authors.json").read_text())
        except (OSError, ValueError):
            continue
        for x in [*(p.get("excluded") or []), *(p.get("left_out") or [])] if isinstance(p, dict) else []:
            if not isinstance(x, dict) or not re.fullmatch(r"[ABC][12]", str(x.get("id", ""))):
                continue
            rem = sf.parent / f"{x['id'][0]}.md"
            body = re.search(rf"^## {x['id']}\n(.*?)(?=^## |\Z)", rem.read_text(errors="replace"), re.M | re.S) if rem.is_file() else None
            what = cut(" ".join((body.group(1) if body else "").split()), 260)
            unrun.append(f"- {sf.parent.name} {x['id']} by {who.get(x['id'][0], '?')}: {what} | {x.get('reason') or 'left out'}: "
                         f"{cut(first(x, 'evidence', 'arithmetic'), 220)}")
    out = ["# Tried before (from the project's records; nearest to this subject first)", "",
           "Evidence, not a veto: a proposal that repeats a line says what is different now (the `open again if`, a changed assumption). An option the user rejected stays out "
           "unless their later words reopen it. A result that closed one design did not close its question. A remedy under 'Not run' was never tested: it may come again "
           "when the number that removed it is answered."]
    for head, items, room, src in (("Disputed by the user, open (no decision rests on the disputed line)", disp, 3000, "process/disputes.md"),
                                   ("Rejected by the user", no, 3000, "process/directives.md, process/goal_card.md"), ("Closed ideas", dead, 5000, "knowledge/graveyard.jsonl"),
                                   ("Derivations that gave no design", der, 2500, "knowledge/derivations.jsonl"),
                                   ("Tests that missed or did not pass", bad, 4000, "knowledge/outcomes.jsonl"),
                                   ("Not run: remedies a selection excluded or left out", unrun, 2500, "process/ideas/*/select.md")):
        got, left = near(items, want, room) if items else ([], 0)
        out += ["", f"## {head} ({src}; {left} more there)" if left else f"## {head} ({src})", *(got or ["none on record"])]
    return "\n".join(out) + "\n"


def main() -> int:
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        sys.exit(__doc__)
    p = Path(sys.argv[1])
    (p / "tried.md").write_text(text(p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
