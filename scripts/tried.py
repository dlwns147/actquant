#!/usr/bin/env python3
"""What was tried, failed or rejected, nearest to a packet's subject first (no decision: extraction only).

  python3 scripts/tried.py <packet folder> [E-NNNN]      writes <packet>/tried.md

`lab.py ideas` runs it for the frozen packet of the idea authors. The subject is the packet's own question and facts.
Sources: the options the user rejected (process/directives.md); the results and decisions of the other open investigations (E-NNNN's own are in its packet
already); the lines settled or dropped in their plans; older outcomes that missed or did not pass (in between, unresolved, diverged)."""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from directives import entries  # noqa: E402
from partner import decision, plan_lines  # noqa: E402

SUBJECT = ("goal.md", "question.md", "facts.md")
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


def near(items: list, want: set, room: int) -> tuple:
    """The lines that share the subject's rarer words, each whole, best first, up to `room` characters; (lines, how many left out)."""
    df = Counter(w for s in items for w in terms(s))
    def score(i):
        t = terms(items[i])
        return sum(math.log(1 + len(items) / df[w]) for w in t & want) / math.sqrt(len(t) + 10) + 0.6 * i / len(items)     # newer first when equal
    out, used = [], 0
    for i in sorted(range(len(items)), key=score, reverse=True):
        if out and used + len(items[i]) > room:
            break
        out.append(items[i]); used += len(items[i])
    return out, len(items) - len(out)


def text(packet: Path, root: Path = Path("."), own: str = "") -> str:
    subject = "\n".join((packet / n).read_text(errors="replace") for n in SUBJECT if (packet / n).is_file())
    if not subject and (root / "CHARTER.md").is_file():
        subject = (root / "CHARTER.md").read_text(errors="replace")
    subject = re.sub(r"(?m)^(Root folder|Plan due because|Idea cycle|Theory stop):.*$|\(its text and criterion[^)]*\)", "", subject)
    want, K = terms(subject), root / "knowledge"
    no = [" ".join(" ".join(e).split()) for e in entries((root / "process/directives.md").read_text(errors="replace"))
          if "rejected:" in " ".join(e)] if (root / "process/directives.md").is_file() else []
    bad = [f"- {x.get('exp', '?')}{' ' + str(x['probe']) if x.get('probe') else ''}: {first(x, 'computed_verdict', 'outcome', 'result')} | "
           f"{first(x, 'finding', 'note')}" for x in rows(K / "outcomes.jsonl")
           if first(x, "finding", "note") and (MISSED.search(v := " ".join(str(x.get(k, "")) for k in ("outcome", "computed_verdict", "verdict", "result")))
                                               or OPEN.search(v) or NOREPEAT.search(first(x, "finding", "note")))]   # E-0098 'in between', diverged (261220-0757)
    over = {x.get("exp") for x in rows(K / "outcomes.jsonl") if not x.get("amends")}
    lab_, shut = [], []                                              # [(time, line)] of the other open investigations; the lines closed in the plans, newest first
    for d in sorted((root / "experiments").glob("E-*"), reverse=True):
        if not (d / "log.md").is_file() or d.name in over:
            continue
        if d.name == own:                                               # its results and decisions are in the packet; the researcher's reading of them would steer the authors
            continue
        lab_ += [(str(x.get("t")), f"- {d.name} {x.get('run') or ''} ({x.get('t')}): {first(x, 'result')}") for x in rows(d / "results.jsonl") if x.get("result")]
        lab_ += [(str(x.get("t")), f"- {d.name} decided ({x.get('t')}): {' '.join(decision(x).split())}")
                 for x in rows(d / "decided.jsonl") if x.get("take") and x.get("round", "") is not None]
        if (d / "plan.md").is_file():
            shut += [f"- {d.name}: {' '.join(x.lstrip('-*| ').split())}" for x in plan_lines((d / "plan.md").read_text(errors="replace"))[1]]
    out = ["# Tried before (from the project's records; nearest to this subject first)", "",
           "Evidence, not a veto: a proposal that repeats a line says what is different now (a changed assumption, another measure). An option the user rejected stays out "
           "unless their later words reopen it. A result that closed one design did not close its question."]
    for head, items, room, src in (("Rejected by the user", no, 10**6, "process/directives.md"),
                                   ("Results and decisions of the other open investigations", [x for _, x in sorted(lab_)], 40000, "experiments/E-*/results.jsonl, decided.jsonl"),
                                   ("Lines of work settled or dropped there, in their researcher's reading", shut[::-1], 14000, "experiments/E-*/plan.md"),
                                   ("Older tests that missed or did not pass", bad, 6000, "knowledge/outcomes.jsonl")):
        got, left = near(items, want, room) if items else ([], 0)
        out += ["", f"## {head} ({src}; {left} less near ones only there)" if left else f"## {head} ({src})", *(got or ["none on record"])]
    return "\n".join(out) + "\n"


def main() -> int:
    if len(sys.argv) not in (2, 3) or not Path(sys.argv[1]).is_dir():
        sys.exit(__doc__)
    p = Path(sys.argv[1])
    (p / "tried.md").write_text(text(p, own="".join(sys.argv[2:])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
