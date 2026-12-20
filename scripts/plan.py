#!/usr/bin/env python3
"""Joint plans (PROCESS.md "Joint plan"): packs the blind packets, records the agreed plan, checks that a start comes
from it. It makes no choice: which plan is adopted is said by the caller, and a plan text is never the PI's own unless
the user said so. Run from the project root (kit.sh: plan / plan_referee call it).

  plan.py new <goal id> <pi draft.md> [--question f] [--because f]   packet process/plans/<id>/; prints "<id> <tier> <why>"
  plan.py card <goal id>                               the goal's card (process/goal_card.md), for a packet
  plan.py referee <id>                                 packet <id>/referee/ with both plans, unnamed, in random order
  plan.py index <goal id>                              the records newer than the goal's last plan (read before your draft)
  plan.py agree <id> codex | referee | user "<words>" [--take pi|codex|referee]     writes <id>/plan.md
  plan.py check <kind> <file>                          exit 1 and the reason when <file>'s `Plan step:` does not hold
  plan.py show                                         the plan in force per goal
  plan.py answered <id> "<words>"                      the user answered the plan's question (words in goal_sources.md)
  plan.py valid <file>                                 exit 1 and the reason when its plan block has a wrong form

Tier (the model is not the PI's choice): astra for the first plan of a goal, after words of the user that change its direction
(the marks in process/goal_sources.md, `changed`) and when three candidates closed since the last strategy review; sol-medium when it answers a
question of the user; sol-low for the next plan inside a set direction. A referee is always astra."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from candidates import block  # noqa: E402

PLANS = Path("process/plans")
KINDS = ("idea", "scout", "derivation", "note", "probe", "first_test", "prereg")
FITS = {"idea": ("idea",), "probe": ("idea", "probe", "first_test", "prereg"), "derivation": ("derivation",), "scout": ("scout",)}
INDEX = (("process/frontier.md", "process/findings.md", "process/observations.md", "process/theses.md",
          "knowledge/claims.jsonl", "knowledge/graveyard.jsonl", "knowledge/outcomes.jsonl", "knowledge/derivations.jsonl", "process/review/open.md"),
         ("process/readings/*/reading.md", "process/derivations/*/derivation.md", "process/derivations/*/review_*.md",
          "process/notes/*/note.md", "process/notes/*/codex/answer.md", "process/review/*/findings.md", "process/grounding/*/grounding.md", "process/consults/*/answer.md",
          "experiments/E-*/results/probes/p*.md", "experiments/E-*/report.md", "experiments/E-*/audit_*.md",
          "scouts/*/gate_*.md", "scouts/*/dispositions.md"))
SHOWN = 120
# PROCESS.md "Portfolio", theory stop; plans made before this keep their steps
THEORY_SINCE = float(os.environ.get("KIT_THEORY_SINCE", 1797625800))       # 2026-12-19 05:30 KST
ROUTE_SINCE = float(os.environ.get("KIT_ROUTE_SINCE", 1797687000))        # 2026-12-19 22:30 KST: where an unmeasured end goes
THEORY_MAX = 3
# 12-20: five plans in a row held the idea step last and were replaced before it. Plans made after this put the method first (`method_first`),
# give each diagnosis its ceiling, and follow each other only for a reason (`due`); they come with the goal's card
METHOD_SINCE = float(os.environ.get("KIT_METHOD_SINCE", 1797701400))       # 2026-12-20 02:30 KST
SEARCH_SINCE = float(os.environ.get("KIT_SEARCH_SINCE", 1797723000))       # 2026-12-20 08:30 KST: search stop and headroom (261220-0813, -0819)
CARD = Path("process/goal_card.md")
CARD_LINES = ("Deliverable", "Final score", "Rivals", "Later", "Dropped")
GOAL_SINCE = float(os.environ.get("KIT_GOAL_SINCE", 1797710400))           # 2026-12-20 05:00 KST: each step names the sentence of the goal it serves
SETTLE = int(os.environ.get("KIT_SETTLE", 600))           # seconds the user's last words rest before a goal is planned again


def die(msg: str):
    sys.exit(f"plan: {msg} (PROCESS.md 'Joint plan')")


def title(f: Path) -> str:
    """The first line that says something: not a fence, a bare key or a bracket."""
    with open(f, errors="replace") as fh:
        for i, ln in enumerate(fh):
            s = ln.strip().lstrip("#>-* ").strip()
            if len(s) > 12 and not s.startswith("```") and not re.fullmatch(r"[\w ]+:\s*[\[{|>]?", s):
                return s[:120]
            if i > 40:
                break
    return ""


def index(root: Path, since: float = 0) -> str:
    out = ["# Records (newest first; paths under the root folder in goal.md)", ""]
    for p in INDEX[0]:
        f = root / p
        if f.is_file() and f.stat().st_size:
            n = sum(1 for _ in open(f, errors="replace"))
            out.append(f"- {p} ({n} lines): grep it")
    fs = []
    for g in INDEX[1]:
        fs += [Path(f) for f in glob.glob(str(root / g)) if os.path.getsize(f) and os.path.getmtime(f) > since]
    fs.sort(key=lambda f: -f.stat().st_mtime)
    for f in fs[:SHOWN]:
        out.append(f"- {f.relative_to(root)} | {time.strftime('%m-%d', time.localtime(f.stat().st_mtime))} | {title(f)}")
    if len(fs) > SHOWN:
        out.append(f"\n{len(fs) - SHOWN} older files not listed; same folders: " + ", ".join(INDEX[1]))
    return "\n".join(out) + "\n"


def meta(d: Path) -> dict:
    try:
        return json.loads((d / "meta.json").read_text())
    except (OSError, ValueError):
        return {}


def agreed(goal: str | None = None) -> list:
    """(time, dir, meta) of agreed plans, newest first."""
    rows = []
    for d in PLANS.glob("*/"):
        m = meta(d)
        if m.get("agreed") and (d / "plan.md").is_file() and goal in (None, m.get("goal")):
            rows.append((m["agreed"], d, m))
    return sorted(rows, key=lambda r: -r[0])


def words() -> Path:
    f = Path("process/goal_sources.md")
    return f if f.is_file() else Path("CHARTER.md")


def step_of(f: Path) -> tuple:
    """(goal, kind, advances) of the plan step a brief names, or Nones."""
    m = re.match(r"`?([\w.-]+)`?[\s/]+(S\d+)\b", line_of(f))
    if not m or not (PLANS / m.group(1) / "plan.md").is_file():
        return None, None, None
    p = in_force(PLANS / m.group(1))
    s = next((s for s in p.get("steps") or [] if s.get("id") == m.group(2)), {})
    return meta(PLANS / m.group(1)).get("goal"), s.get("kind"), s.get("advances")


def theory_stop(goal: str) -> list:
    """The goal's newest ended derivations when the last three or more all ended without a design, else []. A result of a
    first_test / prereg step of the goal (or a probe step that advances `test`), or a plan the user chose, starts the count again. A derivation from before the
    plans names no goal and counts for each."""
    since = max([m["agreed"] for _, _, m in agreed(goal) if m.get("by") == "user"] or [0])
    briefs = [(b, b.parent.parent / "results/probes" / (b.name[5:].split(".")[0] + ".md"))
              for b in Path(".").glob("experiments/*/calls/exec_p*.PROMPT.md")]
    briefs += [(b, b.parent / "report.md") for b in Path(".").glob("experiments/*/prereg.md")]
    for b, res in briefs:
        if res.is_file() and res.stat().st_mtime > since:
            g, k, adv = step_of(b)
            if g == goal and (k in ("idea", "first_test", "prereg") or adv == "test"):
                since = res.stat().st_mtime
    rows = {}
    f = Path("knowledge/derivations.jsonl")
    for ln in f.read_text(errors="replace").splitlines() if f.is_file() else []:
        try:
            x = json.loads(ln)
        except ValueError:
            continue
        if isinstance(x, dict) and x.get("id"):
            rows.setdefault(str(x["id"]), {}).update({k: v for k, v in x.items() if v})
    ds = []
    for d in Path("process/derivations").glob("*/derivation.md"):
        x = next((r for i, r in rows.items() if d.parent.name == i or d.parent.name.startswith(i + "-")), None)
        if x:
            ds.append((d.stat().st_mtime, d.parent.name, x, step_of(d.parent / "task.md")[0]))
    out = []
    for t, name, x, g in sorted(ds, key=lambda r: -r[0]):
        st, v = str(x.get("status", "")).lower(), str(x.get("verdict", "")).lower()
        if g not in (None, goal) or not re.search(r"known|valid|blocked|closed|stopped", st + " " + v):
            continue                                                         # another goal's, or still being written
        if t <= since or not re.match(r"\W*(none|unsupported|$)", str(x.get("design", "")).lower()):
            break
        out.append(name)
    return out if len(out) >= THEORY_MAX else []


STOP = ("the newest derivations of this goal ended without a design ({ids}): the plan's first step is a comparison that reaches "
        "the goal's final score (idea, first_test, prereg, or a probe that advances `test`; the missing strongest baselines count), not a scout, derivation or "
        "note; a change of scope goes to the user in `ask:`. When the user asked for this goal's theory or model now or first: `method_step: \"theory first: "
        "user '<their words>'; route: <another account or model class> instead of <what each of these assumed, by id>; forecast: <what it predicts "
        "that they did not>\"`, S1 that one derivation, the missing comparisons beside it")


def stop_text(goal: str) -> str:
    s = theory_stop(goal)
    return STOP.format(ids=", ".join(s[:4])) if s else ""


FACTS = ("experiments/*/results/probes/p*.md", "experiments/*/report.md", "process/readings/*/reading.md", "process/derivations/*/derivation.md",
         "process/derivations/*/review_*.md", "process/goal_sources.md", "process/disputes.md")


ADOPTED = re.compile(r"(?:->|\|)\s*(?:adopted|first[ _]test)\b", re.I)   # a disposition's own verdict, not prose about adoption (261220-1312)


def searches(goal: str) -> list:
    """(end time, folder, passed) of this goal's ended searches: every scout folder of the goal with dispositions.md (a gap batch or a gated design of
    a plan step; its end is batch.done, else dispositions.md; passed: a candidate adopted or sent to a first test), every idea cycle (passed: its
    selection kept a remedy and its trial did not end `winner: none`)."""
    out = []
    for d in Path("scouts").glob("*/dispositions.md") if Path("scouts").is_dir() else []:
        if goal_of(d.parent / "areas.md") == goal:
            e = d.parent / "batch.done"
            out.append(((e if e.is_file() else d).stat().st_mtime, d.parent, bool(ADOPTED.search(d.read_text(errors="replace")))))
    for c in Path("process/ideas").glob("*/cycle.done") if Path("process/ideas").is_dir() else []:
        s = c.parent / "start.md"
        m = re.match(r"`?([\w.-]+)`?[\s/]+S\d+", line_of(s)) if s.is_file() else None
        none = "every remedy was excluded" in c.read_text(errors="replace") or re.search(r"^\W*winner:\s*none\b", "".join(
            g.read_text(errors="replace") for g in Path("process/readings").glob(f"*/reading.md") if c.parent.as_posix() in g.read_text(errors="replace")), re.M)
        if m and meta(PLANS / m.group(1)).get("goal") == goal:
            out.append((c.stat().st_mtime, c.parent, not none))
    return sorted(out, key=lambda r: r[0])


def goal_of(f: Path) -> str:
    """The goal of the plan a file's `Plan step: <plan> S<n>` line names ('' when none)."""
    m = re.match(r"`?([\w.-]+)`?[\s/]+S\d+", line_of(f)) if f.is_file() else None
    return str(meta(PLANS / m.group(1)).get("goal") or "") if m else ""


def search_stop(goal: str, f: Path | None = None) -> str:
    """Why another search of this goal may not start (user 12-20, 261220-0813): the last one passed nothing and the new one names no fact since
    (`Changed since <that search>: <a result, reading, derivation or user words newer than its end>: <the premise it changes>`)."""
    s = searches(goal)
    if not s or s[-1][2]:
        return ""
    t, d, _ = s[-1]
    if f is not None and f.is_file():
        for m in re.finditer(r"^\W*Changed since\b([^:]*):\s*`?([\w./-]+)`?\s*:\s*(\S.{9,})$", f.read_text(errors="replace"), re.M):
            if d.name not in m.group(1):
                continue                                         # it names another search than the last one
            x = Path(m.group(2))
            if x.is_file() and x.stat().st_mtime > t and any(x.match(g) for g in FACTS):
                return ""
    return (f"the last search of this goal ({d}) passed nothing and no fact came since: another search starts only with "
            f"'Changed since {d.name}: <a result, reading, derivation or the user's words newer than it>: <the premise it changes>'; "
            "else the plan's first step is a probe, derivation or note that separates the candidate explanations, or a question to the user")


def asks(*files: Path) -> list:
    """The questions to the user in the plans' `measures`, none left out."""
    out = []
    for f in files:
        p = block(f.read_text(errors="replace"), "plan") if f.is_file() else None
        m = re.search(r"\bask:\s*(.+)", str(p.get("measures", "")), re.S) if isinstance(p, dict) else None
        q = " ".join(m.group(1).split()) if m else ""
        if len(q) > 8 and not re.match(r"none\b", q, re.I) and q not in out:
            out.append(q)
    return out


def ideas_on(d: Path | None = None) -> bool:
    """The project runs idea cycles (kit.json), and the plan in that folder was made after they began."""
    import idea
    t = idea.since()
    return bool(t) and (d is None or meta(d).get("made", 0) >= t)


def no_scout(p: dict, who: str) -> None:
    for s in p["steps"]:
        if s["kind"] == "scout":
            die(f"{who} {s['id']}: this project looks for methods by an `idea` step, not a `scout` (PROCESS.md 'Step 1: Idea cycle')")


def said(w: str, days: int = 14) -> bool:
    """Do those words stand in a message the user typed into a session of this project (its folder or up to two above)? Under ten
    characters they must be the whole message. Where no transcript marks who typed (another machine, an older client), the record
    of the user's words decides."""
    base, want, marked = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "projects", " ".join(w.split()), False
    here = Path.cwd().resolve()
    for p in (here, *list(here.parents)[:2]):
        for f in (base / re.sub(r"[^A-Za-z0-9]", "-", str(p))).glob("*.jsonl"):
            if f.stat().st_mtime < time.time() - days * 86400:
                continue
            for ln in open(f, errors="replace"):
                if '"kind":"human"' not in ln or '"tool_result"' in ln:
                    continue
                try:
                    x = json.loads(ln)
                    c = x["message"]["content"]
                except (ValueError, KeyError, TypeError):
                    continue
                if not isinstance(x.get("origin"), dict) or x["origin"].get("kind") != "human":
                    continue
                marked = True
                got = " ".join((c if isinstance(c, str) else " ".join(b.get("text", "") for b in c if isinstance(b, dict))).split())
                if want == got or (len(want) >= 10 and want in got):
                    return True
    return not marked and want in " ".join(words().read_text(errors="replace").split())


def flat(s) -> str:
    return " ".join(re.sub(r"[*_`\"'“”‘’]", "", str(s)).lower().split())


def recorded(goal: str) -> str:
    """The goal's own text: the charter, the user's words, the goal's card without what was dropped."""
    return flat("\n".join([Path("CHARTER.md").read_text(errors="replace"), words().read_text(errors="replace"),
                           re.sub(r"^- Dropped:.*?(?=^- |\Z)", "", card(goal), flags=re.M | re.S)]))


def theory_first(p: dict, goal: str, who: str) -> bool:
    """The user wants this goal's theory or model now or first: S1 may be a derivation. After a theory stop it takes another route, one derivation
    a plan, so the route is judged before the next (user 12-20: the stop kept two projects from the modelling they were asked for)."""
    w = " ".join(str(p.get("method_step", "")).split())
    if not re.match(r"theory first\b", w):
        return False
    if p["steps"][0]["kind"] != "derivation":
        die(f"{who}: 'method_step: theory first' goes with a derivation as S1")
    q = re.search(r"user:?\s*[\"“'‘](.{4,}?)[\"”'’]\s*(?:;|$)", w)
    own = [e for e in entries(words()) for m in [re.search(r"\[for:\s*([^;\]]+);", e)] if not m or {goal.lower(), "all"} & set(re.split(r"[,\s]+", m.group(1).strip().lower()))]
    asked = flat("\n".join([Path("CHARTER.md").read_text(errors="replace"), *own]))             # never the card: its lines say what counts, not what comes first
    if not q or len(flat(q.group(1))) < 4 or flat(q.group(1)) not in asked or not re.search(r"theor|model|deriv|math|pro[ov]|이론|모델|유도|수학|증명", q.group(1), re.I):
        die(f"{who}: 'method_step: theory first: user \"<words>\"' quotes, as recorded in {words()} or CHARTER.md, the user asking for this goal's theory or model now or first")
    ended = [re.match(r"[A-Za-z]+[-_]?\d+|.+", n).group(0) for n in theory_stop(goal)[:THEORY_MAX]]
    route = re.search(r"\broute:\s*(.{20,}?)\s*;\s*forecast:\s*\S.{9,}", w)
    if ended and (not route or [n for n in ended if not re.search(rf"(?<![\w-]){re.escape(n)}(?!\d)", route.group(1))]):
        die(f"{who}: the last derivations gave no design: add 'route: <another account or model class> instead of <what each assumed: {', '.join(ended)}>; "
            "forecast: <what it predicts that they did not>'")
    if ended and p["caps"]["derivations"] != 1:
        die(f"{who}: after derivations without a design a new route gets one derivation (caps.derivations: 1); its result decides the next")
    return True


def goal_lines(p: dict, goal: str, who: str) -> None:
    """Each step quotes the sentence of the goal it serves, or names the step of this plan it makes possible; the evaluation stands on published practice."""
    text, ids, up = recorded(goal), [s["id"] for s in p["steps"]], {}
    for s in p["steps"]:
        a, _, b = re.sub("→", "->", " ".join(str(s.get("goal_line", "")).split())).partition("->")
        a = a.strip()
        if len(b.strip()) < 10 or not (a in ids or (len(flat(a)) >= 8 and flat(a) in text)):
            die(f"{who} {s['id']}: `goal_line: \"<words copied from CHARTER.md, the user's words or the goal's card, not its Dropped line> -> <what is closer when "
                f"this step is done, and which decision that changes>\"`, or `S<k> -> <why S<k> needs it>`; not found there: '{a[:80]}'. A step that serves no sentence of the goal is no step")
        up[s["id"]] = a if a in ids else ""
    for i in ids:
        seen, k = set(), i
        while up[k]:
            if k in seen:
                die(f"{who} {i}: its goal_line leads round to itself, to no sentence of the goal")
            seen.add(k); k = up[k]
    m = " ".join(str(p.get("measures", "")).split())
    if not re.search(r"\b(practice|confirmed):\s*\S.{9,}", m):
        die(f"{who}: `measures` says 'practice: <what published work on this scores with, and what that misses>, <source>' (none found: say what was searched) "
            "or 'confirmed: <the user's words>, <source>'")
    ask = re.search(r"\bask:\s*(.*)", m)
    bad = re.search(r"\b(?:[A-Z]{1,4}-\d{2,}|drv-\w+|S\d)\b", ask.group(1)) if ask else None
    if bad:
        die(f"{who}: the question to the user holds '{bad.group(0)}': ask in words a reader without the records understands, with what each answer changes")


def first_ok(p: dict, goal: str, who: str) -> None:
    if theory_first(p, goal, who):
        return
    why = stop_text(goal) if p["steps"][0]["kind"] in ("scout", "derivation", "note") else ""
    if why:
        die(f"{who}: {why}")


def method_first(p: dict, goal: str, who: str) -> None:
    """The plan starts with the step that makes or scores a method of ours; measurements run beside it, never before it (user 12-20)."""
    if theory_first(p, goal, who):
        return
    w, s, m = " ".join(str(p.get("method_step", "")).split()), p["steps"][0], str(p.get("method", "none")).strip().lower()
    if re.match(r"not needed\b", w):
        q = re.search(r"[\"“'](.{4,})[\"”']", w)
        if q and " ".join(q.group(1).split()) in " ".join(words().read_text(errors="replace").split()):
            return
        die(f"{who}: 'method_step: not needed' quotes the user's words, as recorded in {words()}, that this goal needs no method of ours")
    if re.match(r"stopped\b", w):
        f = next((x for x in re.findall(r"[\w./-]+\.(?:md|jsonl?)\b", w) if Path(x).is_file()), None)
        a = re.search(r"\bask:\s*(.{9,})", str(p.get("measures", "")), re.S)
        if f and a:
            return
        die(f"{who}: 'method_step: stopped: <what showed that this deficit is not there or cannot be won>, <file>' needs that file and, in "
            "`measures`, an `ask:` that puts the next direction to the user")
    if s["kind"] in ("probe", "derivation", "note") and (search_stop(goal) or re.match(r"\W*unknown:", " ".join(str(p.get("headroom", "")).split()))):
        return                                       # one diagnostic first: the search passed nothing, or nobody knows the headroom (261220-0813, -0819)
    test = s["kind"] in ("first_test", "prereg") or (s["kind"] == "probe" and re.search(r"\btest\b", str(s.get("advances", ""))))
    if s["kind"] == "idea" or (test and (m.startswith("new") or (stop_text(goal) and not ideas_on()))):
        return
    if m.startswith("new"):
        die(f"{who}: the goal has a method of its own: S1 is the smallest run that gives it the goal's final score (first_test, idea, prereg, or a "
            "probe that advances `test`; a cheap check that could kill it is that run's first stage)")
    if ideas_on() or s["kind"] not in ("scout", "first_test"):
        die(f"{who}: the goal has no method of ours: S1 is the step that makes one ({'idea' if ideas_on() else 'scout, or the first_test of a design in hand'}); "
            "the strongest existing method is an arm of its trial, and measurements run beside it as S2..S4. Else `method_step: not needed: user "
            "\"<words>\"` or `stopped: <why>, <file>`")


def begun(pid: str, sid: str) -> bool:
    """Something was started under that step."""
    return any(names(line_of(f), pid) and re.search(rf"\b{sid}\b", line_of(f)) for g in
               ("process/ideas/*/start.md", "scouts/*/areas.md", "process/derivations/*/task.md", "experiments/*/calls/exec_*.PROMPT.md",
                "experiments/*/prereg.md") for f in Path(".").glob(g))


def replans(goal: str, d: Path, since: float) -> str:
    """Why the plan in force is over, from the records, or ''."""
    for f in sorted(Path("process/readings").glob("*/reading.md")):
        if f.stat().st_mtime >= since:
            for pl in re.findall(r"^\s*plan:\s*(.*)$", f.read_text(errors="replace"), re.M):
                own = part(pl, d.name)
                to = re.findall(r"(?:->|→)\s*(S\d+|replan|stop)\b", re.split(r"(?<=\bstop)[.;|]\s|(?<=\breplan)[.;|]\s|(?<=S\d)[.;|]\s", own)[0])
                if names(pl, d.name) and (re.search(r"\buncovered\b", own) or (to and to[-1] in ("replan", "stop"))):
                    return f"{f} ends it"
    caps = in_force(d).get("caps") or {}
    for k, g in (("scouts", "scouts/*/areas.md"), ("derivations", "process/derivations/*/task.md")):
        if caps.get(k) and sum(names(line_of(x), d.name) for x in Path(".").glob(g)) >= caps[k]:
            return f"its {k} are spent"
    return ""


def card(goal: str) -> str:
    """The goal's section of process/goal_card.md, or ''."""
    m = re.search(rf"^## {re.escape(goal)}(?=\s).*?(?=^## |\Z)", CARD.read_text(errors="replace"), re.M | re.S) if CARD.is_file() else None
    return m.group(0).strip() + "\n" if m else ""


def card_ok(goal: str) -> str:
    c = card(goal)
    miss = [k for k in CARD_LINES if not re.search(rf"^- {k}:[ \t]*\S.{{3,}}", c, re.M)]
    if miss:
        die(f"{CARD} has no complete card of {goal} (missing: {', '.join(miss)}): write it from the user's words and the charter, each line with "
            "its source (templates/goal_card.md)")
    if len(c) > 2000:
        die(f"the card of {goal} in {CARD} is {len(c)} characters: at most 2,000, what every plan must hold and nothing else")
    return c


def digest() -> str:
    return hashlib.sha256(words().read_bytes()).hexdigest()[:16]


def entries(f: Path) -> list:
    """Entries of goal_sources.md: a line that starts with '- ' and the lines that continue it."""
    out = []
    for ln in f.read_text(errors="replace").splitlines() if f.is_file() else []:
        if ln.startswith("- "):
            out.append(ln)
        elif ln.strip() and out:
            out[-1] += " " + ln.strip()
    return [" ".join(e.split()) for e in out]


def changed(prev: Path, goal: str) -> set:
    """What the user's words since that plan are for this goal: of {direction, question, answer, how to work}. A new entry
    without its mark is a direction for every goal; no copy of the old words, or other text changed: a direction too."""
    old = prev / "user_words.md"
    if meta(prev).get("words") == digest():
        return set()
    if not old.is_file() or words().name == "CHARTER.md":
        return {"direction"}
    had = entries(old)
    now = entries(words())
    new = [e for e in now if e not in had]
    if not new or any(e not in now for e in had):
        return {"direction"}
    out = set()
    for e in new:
        m = re.search(r"\[for:\s*([^;\]]+);\s*(direction|question|answer|how to work)\s*\]\W*$", e, re.I)
        if not m:
            return {"direction"}
        if {goal.lower(), "all"} & set(re.split(r"[,\s]+", m.group(1).strip().lower())):
            out.add(m.group(2).lower())
    return out


def validate(p, who: str, fresh: float = -1, headroom: bool = True) -> dict:
    """The form of a plan. fresh: when it was written, -1 for one whose later rules are not asked."""
    if not isinstance(p, dict):
        die(f"{who} has no ```plan block")
    steps = p.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= 4:
        die(f"{who}: one to four steps")
    ids = [str(s.get("id")) for s in steps if isinstance(s, dict)]
    if len(ids) != len(steps) or len(set(ids)) != len(ids) or not all(re.fullmatch(r"S\d+", i) for i in ids):
        die(f"{who}: every step needs its own id S1, S2, ...")
    for s in steps:
        if s.get("kind") not in KINDS:
            die(f"{who} {s['id']}: kind '{s.get('kind')}' is not one of {', '.join(KINDS)}")
        br = s.get("branches") or []
        if len(br) < 2:
            die(f"{who} {s['id']}: at least two outcomes, each '<outcome> -> <step> | replan | stop'")
        if fresh >= ROUTE_SINCE and s["kind"] in ("probe", "first_test", "idea") and not any(re.match(r"\W*not measured\b", str(b), re.I) and
                                                                      re.search(r"(?:->|→)\W*S\d+", str(b)) for b in br):
            die(f"{who} {s['id']}: add the branch 'not measured (<a failed check, the cap, a missing input, too imprecise>): <the repair or the "
                "cheaper fallback> -> S<k>': such an end is repaired inside the plan (once), it is no reason for a new plan")
        for b in br:
            # words around the target are fine ("-> record it and replan", 261219-0250); none, or two different ones, is not
            t = set(re.findall(r"(?<![A-Za-z0-9])(S\d+|replan|stop)(?![A-Za-z0-9])", re.split(r"->|→", str(b))[-1])) \
                if re.search(r"->|→", str(b)) else set()
            if len(t) != 1 or (min(t)[0] == "S" and min(t) not in ids):
                die(f"{who} {s['id']}: branch '{b}' leads to no step, replan or stop (one target after '->')")
        if fresh >= METHOD_SINCE and len(steps) > 1 and s is not steps[-1] and not any(
                re.search(r"(?:->|→).*\bS\d+", str(b)) and not re.match(r"\W*not measured\b", str(b), re.I) for b in br):
            die(f"{who} {s['id']}: every result of it ends the plan: name the step that follows for at least one (`replan` only where the result "
                "changes the question or the route)")
        if fresh >= METHOD_SINCE and s["kind"] in ("probe", "derivation", "note") and not re.match(
                r"\W*(at most\b.*\d.*\w[./]\w|" + (r"measured here\b.{10,}|" if s["kind"] == "probe" else "") + r"(baseline|setup|trial)\b.{5,})", str(s.get("ceiling", "")), re.I | re.S):
            die(f"{who} {s['id']}: add `ceiling:` 'at most <gain on the goal's final score if what it studies were corrected perfectly>, <file>' | "
                "'measured here: <the oracle or restore arm that gives it>' (a probe) | 'baseline: <the existing method it scores>' | 'setup: <what>' | "
                "'trial: <the method it scores>'")
    h = " ".join(str(p.get("headroom", "")).split())
    if headroom and fresh >= SEARCH_SINCE and not (re.search(r"\b(bound|unknown):\s*\S.{4,}", h) and re.search(r"\bdetectable:\s*\S.{4,}", h)):
        die(f"{who}: add `headroom: \"bound: at most <gain on the final score any method could show here>, <file> | unknown: <why>; detectable: <the "
            "smallest effect the planned test resolves, from its design, units and measured spread, file>; so: <what the two numbers decide>\"`")
    caps = p.get("caps")
    if not isinstance(caps, dict) or not all(isinstance(caps.get(k), int) for k in ("scouts", "derivations")):
        die(f"{who}: caps need whole numbers for scouts and derivations")
    for k in ("scout", "derivation"):
        if fresh >= METHOD_SINCE and caps[k + "s"] < sum(s["kind"] == k for s in steps):
            die(f"{who}: caps.{k}s is {caps[k + 's']}, less than its {k} steps: they could not start")
    return p


def plan_of(f: Path, who: str) -> dict:
    if not f.is_file() or not f.stat().st_size:
        die(f"{who}: {f} is missing or empty")
    return validate(block(f.read_text(errors="replace"), "plan"), who, min(f.stat().st_mtime, meta(f.parent).get("made", 9e12)), asked(f))


def asked(f: Path) -> bool:
    """The plan's folder was made with a prompt that asks for `headroom` (a project syncs the kit later than its date)."""
    d = f.with_suffix("").with_suffix("") if f.name.endswith(".pi.md") else f.parent
    d = d.parent if d.name == "referee" else d
    pr = d / "PROMPT.md"
    return not pr.is_file() or "headroom:" in pr.read_text(errors="replace")


def in_force(d: Path) -> dict:
    """An agreed plan passed the form check of its day: a later rule never refuses it (261219-0340)."""
    p = block((d / "plan.md").read_text(errors="replace"), "plan")
    return p if isinstance(p, dict) else die(f"{d}/plan.md has no readable ```plan block")


def _norm_obj(v):
    if isinstance(v, dict):
        return {k: _norm_obj(val) for k, val in sorted(v.items())}
    if isinstance(v, list):
        return [_norm_obj(x) for x in v]
    if isinstance(v, str):
        return " ".join(v.split())
    return v


def _plans_equal(p1: dict, p2: dict) -> bool:
    s1, s2 = p1.get("steps"), p2.get("steps")
    if not (isinstance(s1, list) and s1 and isinstance(s2, list) and s2):
        return False
    return _norm_obj(p1) == _norm_obj(p2)


def new(a) -> int:
    from watch import strategy_due
    draft = Path(a.draft)
    plan_of(draft, "your own plan (write it first: the two are blind to each other)")
    if a.question and not Path(a.question).is_file():
        die(f"question file {a.question} not found")
    if ideas_on():
        no_scout(plan_of(draft, "your own plan"), "your own plan")
    strict = time.time() >= METHOD_SINCE
    if strict:
        method_first(plan_of(draft, "your own plan"), a.goal, "your own plan")
        card_ok(a.goal)
    if time.time() >= GOAL_SINCE:
        goal_lines(plan_of(draft, "your own plan"), a.goal, "your own plan")
    prev = agreed(a.goal)
    w, last = words(), max([meta(d).get("made", 0) for d in PLANS.glob("*/") if meta(d).get("goal") == a.goal] or [0])
    wait = w.stat().st_mtime + SETTLE - time.time()
    if w.name != "CHARTER.md" and time.time() - last < 3600 and w.stat().st_mtime > last and wait > 0:
        die(f"the user is still writing (last words under {SETTLE // 60} min old) and this goal was planned within the hour: plan once, "
            f"at {time.strftime('%H:%M', time.localtime(time.time() + wait + 60))}, with all their words; go on with other work")
    said = changed(prev[0][1], a.goal) if prev else set()
    try:
        replan_since = datetime.strptime(os.environ.get("REPLAN_SINCE", "2026-12-20 02:30 +0900"), "%Y-%m-%d %H:%M %z").timestamp()
    except ValueError:
        replan_since = float("inf")
    if strict and "direction" in said and CARD.stat().st_mtime < w.stat().st_mtime:
        die(f"the user's words changed this goal since {CARD} was written: bring the card up to date first")
    over = replans(a.goal, prev[0][1], prev[0][0]) if prev else ""
    if a.because:
        b = Path(a.because)
        if not prev or not b.is_file() or not b.stat().st_size or b.stat().st_mtime <= prev[0][0] or b.suffix not in (".md", ".jsonl", ".json") \
                or re.search(r"(^|/)process/plans/|RESEARCH\.md$|decisions\.jsonl$|\.pi\.md$", b.as_posix()):
            die(f"--because names the record (a derivation's review, a gate, a trial's result), newer than the plan in force, that ended it: not {b}")
        near = [b, *(x for d in (b.parent, b.parent.parent) for x in (d / "task.md", d / "areas.md", d / "start.md", d / "plan.md"))]
        if not any(names(x.read_text(errors="replace"), prev[0][1].name) for x in near if x.is_file()):
            die(f"{b} belongs to no step of {prev[0][1].name}: neither it nor the task.md / areas.md / start.md beside it names that plan")
        over = over or f"{b} ends it"
    if prev and time.time() >= replan_since and not ((a.question and meta(prev[0][1]).get("words") != digest()) or said & {"direction", "question"} or over or strategy_due()):
        die(f"plan {prev[0][1].name} is in force and nothing ended it: no reading says `replan`, `stop` or `uncovered`, its caps are not spent, "
            "and the user set no direction. Go on with the step its branch names; a step that ended without a reading: --because <its record>")
    if not prev:
        tier, why = "astra", "first plan of this goal"
    elif "direction" in said:
        tier, why = "astra", f"the user's words changed this goal's direction ({words()})"
    elif strategy_due():
        tier, why = "astra", "three or more candidates closed since the last strategy review"
    elif a.question or "question" in said:
        tier, why = "sol-medium", "a question of the user"
    else:
        tier, why = "sol-low", "next plan inside a set direction" + (f" ({over})" if over else "")
    base = time.strftime("%m%d-%H%M") + "-" + re.sub(r"[^\w]+", "_", a.goal)
    pid, n = base, 1
    while (PLANS / pid).exists():
        n += 1; pid = f"{base}-{n}"
    d = PLANS / pid
    d.mkdir(parents=True)
    root = Path.cwd().resolve()
    shutil.copy("CHARTER.md", d / "CHARTER.md")
    if words().name != "CHARTER.md":
        shutil.copy(words(), d / "user_words.md")
    import subprocess
    r = subprocess.run([sys.executable, str(HERE / "directives.py"), "all"], capture_output=True, text=True)
    (d / "directives.md").write_text(r.stdout if r.returncode == 0 else "(none)\n")
    if a.question:
        shutil.copy(a.question, d / "question.md")
    if prev:
        shutil.copy(prev[0][1] / "plan.md", d / "last_plan.md")
    if card(a.goal):
        (d / "goal_card.md").write_text(card(a.goal))
    if Path("process/disputes.md").is_file():
        shutil.copy("process/disputes.md", d / "disputes.md")
    (d / "index.md").write_text(index(root))
    (d / "goal.md").write_text(f"Goal: {a.goal} (its text and criterion: CHARTER.md)\nPlan due because: {why}\nRoot folder: {root}\n"
                                 + ("Idea cycle: on (a new method comes from an `idea` step; no `scout` steps)\n" if ideas_on() else "")
                                 + (f"Theory stop: {stop_text(a.goal)}\n" if stop_text(a.goal) else "")
                                 + (f"Search stop: {search_stop(a.goal)}\n" if search_stop(a.goal) else ""))
    shutil.copy("prompts/plan.md", d / "PROMPT.md")
    shutil.copy2(draft, PLANS / f"{pid}.pi.md")
    (d / "meta.json").write_text(json.dumps({"goal": a.goal, "tier": tier, "why": why, "words": digest(), "made": time.time()}))
    print(pid, tier, why)
    return 0


def referee(a) -> int:
    d, r = PLANS / a.id, PLANS / a.id / "referee"
    pi, cx = PLANS / f"{a.id}.pi.md", d / "codex.md"
    p_pi, p_cx = plan_of(pi, "the PI's plan"), plan_of(cx, "Codex's plan")
    if r.exists():
        die(f"{a.id} already went to a referee: adopt its plan or ask the user")
    if not getattr(a, "force", False) and _plans_equal(p_pi, p_cx):
        die(f"{a.id}: PI and Codex wrote the exact same plan; skip the astra referee and run "
            f"`python3 scripts/plan.py agree {a.id} codex` (or pass --force)")
    r.mkdir()
    for n in ("CHARTER.md", "user_words.md", "goal_card.md", "directives.md", "question.md", "last_plan.md", "index.md", "goal.md", "disputes.md"):
        if (d / n).is_file():
            shutil.copy(d / n, r / n)
    pair = [pi, cx]
    random.shuffle(pair)
    fence = re.compile(r"```plan\s*\n.*?```", re.S)
    for name, f in zip("AB", pair):                 # the block alone: the prose around it shows who wrote it
        (r / f"{name}.md").write_text(fence.findall(f.read_text(errors="replace"))[-1] + "\n")
    shutil.copy("prompts/plan_referee.md", r / "PROMPT.md")
    m = meta(d); m["A"] = "pi" if pair[0] == pi else "codex"
    (d / "meta.json").write_text(json.dumps(m))
    return 0


def agree(a) -> int:
    d = PLANS / a.id
    m = meta(d)
    if not m:
        die(f"no plan {a.id}")
    if m.get("agreed"):
        die(f"{a.id} is already agreed; a change is a new plan")
    files = {"codex": d / "codex.md", "referee": d / "referee.md", "pi": PLANS / f"{a.id}.pi.md"}
    take = a.by
    if a.by == "user":
        if not a.words or len(a.words.strip()) < 2:
            die("a plan the user chose quotes their words")
        if ideas_on() and not said(a.words):
            die("no message of the user in this project's sessions holds those words: quote them exactly")
        take = a.take or ("referee" if files["referee"].is_file() else "codex")
    elif a.take:
        die("--take goes with the user's words only: a plan the PI wrote runs only by the referee's or the user's word")
    p = plan_of(files[take], f"the {take} plan")
    if a.by != "user" and m.get("made", 0) >= THEORY_SINCE:
        first_ok(p, m["goal"], f"the {take} plan")
    if a.by != "user" and m.get("made", 0) >= METHOD_SINCE:
        method_first(p, m["goal"], f"the {take} plan")
    if a.by != "user" and m.get("made", 0) >= GOAL_SINCE:
        goal_lines(p, m["goal"], f"the {take} plan")
    if a.by != "user" and str(p.get("undecided", "none")).strip().lower() not in ("none", "", "null"):
        die(f"the referee left it to the user: {p['undecided']}")
    if a.by == "codex" and (d / "referee").exists():
        die("it went to a referee: adopt the referee's plan")
    if ideas_on(d):
        no_scout(p, f"the {take} plan")
    body = re.findall(r"```plan\s*\n.*?```", files[take].read_text(errors="replace"), re.S)[-1]
    by = f"user: \"{a.words.strip()}\" ({take} plan)" if a.by == "user" else f"{a.by} ({files[take]})"
    (d / "plan.md").write_text(f"# Plan {a.id}\nGoal: {m['goal']}\nAgreed: {by}\n\n{body}\n")
    m.update(agreed=time.time(), by=a.by, take=take, ask=asks(files[take]))
    (d / "meta.json").write_text(json.dumps(m))
    print(f"{a.id} in force for {m['goal']}: " + "; ".join(f"{s['id']} {s['kind']}: {s['does']}" for s in p["steps"]))
    if m["ask"]:
        print("ASK THE USER in this turn, one question in plain Korean, no ids or project terms, with what each answer changes (already answered: "
              f"plan.py answered {a.id} \"<their words>\"):\n" + "\n".join(f"- {q}" for q in m["ask"]))
    left = [q for q in asks(d / "codex.md", files["pi"]) if q not in m["ask"]]
    if left:
        print("Not asked, the plan in force settles it by its `measures` / `settled` (say so if it does not):\n" + "\n".join(f"- {q}" for q in left))
    return 0


def show_index(a) -> int:
    prev = agreed(a.goal)
    print(index(Path.cwd().resolve(), prev[0][2].get("made", 0) if prev else 0))
    return 0


def answered(a) -> int:
    d = PLANS / a.id
    m, flat = meta(d), lambda s: " ".join(s.split())
    if not m:
        die(f"no plan {a.id}")
    if len(a.words.strip()) < 2 or flat(a.words) not in flat(words().read_text(errors="replace")):
        die(f"those words are not in {words()}: record the user's answer there first, verbatim")
    m["answered"] = a.words.strip()
    (d / "meta.json").write_text(json.dumps(m))
    return 0


def valid(a) -> int:
    f = Path(a.file)
    p, m = plan_of(f, "the plan"), meta(f.parent)
    if f.name == "plan.md" and m.get("by") == "user":                        # the user chose it: its form only
        return 0
    if m.get("goal") and m.get("made", 0) >= THEORY_SINCE:
        first_ok(p, m["goal"], "the plan")
    if m.get("goal") and m.get("made", 0) >= METHOD_SINCE:
        method_first(p, m["goal"], "the plan")
    if m.get("goal") and m.get("made", 0) >= GOAL_SINCE:
        goal_lines(p, m["goal"], "the plan")
    if ideas_on(f.parent):
        no_scout(p, "the plan")
    return 0


def line_of(f: Path) -> str:
    m = re.search(r"^\W*Plan step:\s*(.*)$", f.read_text(errors="replace"), re.M) if f.is_file() else None
    return m.group(1).strip() if m else ""


def names(s: str, pid: str) -> bool:
    return bool(re.search(rf"(?<![\w.-]){re.escape(pid)}(?![\w.-])", s))


def part(line: str, pid: str) -> str:
    """What a reading's `plan:` line says about this plan: one reading may serve two plans (261219-1026)."""
    ms = list(re.finditer(r"(?<![\w.-])\d{4}-\d{4}-[\w-]+", line))
    if len({m.group(0) for m in ms}) < 2:
        return line
    ends = [m.start() for m in ms[1:]] + [len(line)]
    own = " ".join(line[m.start():e] for m, e in zip(ms, ends) if m.group(0) == pid)
    return own if re.search(r"->|→|\buncovered\b", own) else line


def uncovered(pid: str, since: float) -> Path | None:
    """A reading newer than the plan that says the result fits none of its branches."""
    for f in sorted(Path("process/readings").glob("*/reading.md")):
        if f.stat().st_mtime >= since:
            for m in re.finditer(r"^\s*plan:\s*(.*)$", f.read_text(errors="replace"), re.M):
                if names(m.group(1), pid) and re.search(r"\buncovered\b", part(m.group(1), pid)):
                    return f
    return None


def check(a) -> int:
    """Prints the step's `advances` word when it holds."""
    f = Path(a.file)
    s = line_of(f)
    form = ("add 'Plan step: <plan id> S<k>' (an agreed plan in process/plans/) or 'Plan step: user: \"<their words>\"' "
            "(a run the user asked for)")
    if not s:
        die(form)
    if re.match(r"user\b", s):
        q = re.search(r"[\"“'](.{4,})[\"”']", s)
        if not q:
            die("'Plan step: user' quotes the user's words")
        import idea
        if idea.since() and f.stat().st_mtime >= idea.since() and not said(q.group(1)):
            die("no message of the user in this project's sessions holds those words: quote them exactly, or name the plan's step")
        print("user")
        return 0
    m = re.match(r"`?([\w.-]+)`?[\s/]+(S\d+)\b", s)
    if not m:
        die(form)
    pid, sid = m.groups()
    d = PLANS / pid
    me = meta(d)
    if not me.get("agreed") or not (d / "plan.md").is_file():
        die(f"{pid} is not an agreed plan: plan.py agree first")
    newest = agreed(me["goal"])[0]
    if newest[1].name != pid:
        die(f"{pid} was replaced by {newest[1].name}")
    p = in_force(d)
    step = next((x for x in p["steps"] if x["id"] == sid), None)
    if not step:
        die(f"{pid} has no step {sid}")
    first = p["steps"][0]["id"]
    if me.get("made", 0) >= METHOD_SINCE and me.get("by") != "user" and sid != first and not begun(pid, first):
        die(f"{pid} {first} has not started: the step that makes or scores our method starts first, the others run beside it")
    text = f.read_text(errors="replace")
    gate = a.kind == "probe" and step["kind"] == "scout" and re.search(r"^\W*Basis:\s*review\s+\S*scouts/\S*gate", text, re.M)
    owed = False        # 261219-0441: the author runs no code; a probe may compute what this step's own derivation asks for
    dv = re.search(r"^\W*(?:Derivation|Resolves):\s*`?([\w.-]+)`?\s+(?:A\d+|constant\b|feasibility\b)", text, re.M)
    if a.kind == "probe" and step["kind"] == "derivation" and dv:
        D = Path("process/derivations") / dv.group(1)
        owed = (D / "derivation.md").is_file() and names(line_of(D / "task.md"), pid) and bool(
            re.search(rf"\b{sid}\b", line_of(D / "task.md")))
    if step["kind"] not in FITS[a.kind] and not gate and not owed:
        die(f"{pid} {sid} is a {step['kind']} step, not a {a.kind}" + (
            "; a probe runs on it only for what its derivation asks: 'Derivation: <id> A<k> | constant c | feasibility', "
            "with that derivation's derivation.md written under this step" if a.kind == "probe" and step["kind"] == "derivation" else ""))
    if a.kind in ("scout", "derivation") and me.get("made", 0) >= THEORY_SINCE and me.get("by") != "user" and stop_text(me["goal"]) and not (
            a.kind == "derivation" and sid == first and theory_first(p, me["goal"], pid)):
        die(stop_text(me["goal"]))
    if a.kind in ("scout", "idea") and f.stat().st_mtime >= SEARCH_SINCE and search_stop(me["goal"], f):
        die(search_stop(me["goal"], f))
    u = uncovered(pid, me["agreed"])
    if u:
        die(f"{u} says the result fits none of the branches of {pid}: make a new plan")
    if a.kind in ("scout", "derivation"):
        g, cap = (("scouts/*/areas.md", "scouts") if a.kind == "scout" else ("process/derivations/*/task.md", "derivations"))
        used = [x for x in Path(".").glob(g) if x.resolve() != f.resolve() and names(line_of(x), pid)]
        if len(used) >= p["caps"][cap]:
            die(f"{pid} allows {p['caps'][cap]} {cap}, {len(used)} started ({', '.join(x.parent.name for x in used[:4])}): "
                "its budget is spent, make a new plan")
    if a.kind == "probe":                          # a step that follows a reading is the one its result leads to
        b = re.search(r"^\W*Basis:\s*reading\s+`?(\S+?)`?\s*$", text, re.M)
        rd = Path(b.group(1)) if b else None
        rd = rd / "reading.md" if rd and rd.is_dir() else rd
        if rd and rd.is_file():
            for pl in re.findall(r"^\s*plan:\s*(.*)$", rd.read_text(errors="replace"), re.M):
                # the branch it lands on comes first; a sentence after it may name the other one (261219-1814)
                own = re.split(r"(?<=\bstop)[.;|]\s|(?<=\breplan)[.;|]\s|(?<=S\d)[.;|]\s|(?<=S\d\d)[.;|]\s", part(pl, pid))[0]
                to = re.findall(r"(?:->|→)\s*(S\d+|replan|stop)\b", own)
                if names(pl, pid) and to and to[-1] != sid:
                    die(f"{rd} says the result leads to {to[-1]}, not {sid}")
    print(step.get("advances", "none"))
    return 0


def show(a) -> int:
    seen = set()
    for t, d, m in agreed():
        if m["goal"] in seen:
            continue
        seen.add(m["goal"])
        p = in_force(d)
        n = {k: sum(names(line_of(x), d.name) for x in Path(".").glob(g))
             for k, g in (("scouts", "scouts/*/areas.md"), ("derivations", "process/derivations/*/task.md"))}
        u = uncovered(d.name, t)
        print(f"PLAN {m['goal']}: {d.name} ({datetime.fromtimestamp(t):%m-%d %H:%M}, by {m['by']}); steps "
              + ", ".join(f"{s['id']} {s['kind']}" for s in p["steps"])
              + f"; scouts {n['scouts']}/{p['caps']['scouts']}, derivations {n['derivations']}/{p['caps']['derivations']}"
              + (f"; NEW PLAN DUE: {u} fits no branch" if u else ""))
        if stop_text(m["goal"]):
            print(f"THEORY STOP {m['goal']}: {stop_text(m['goal'])}")
        if m.get("ask") and not m.get("answered"):
            print(f"ASK THE USER ({d.name}, unanswered): " + " | ".join(m["ask"]))
    for d in sorted(PLANS.glob("*/")):
        m = meta(d)
        if m and not m.get("agreed") and (d / "codex.md").is_file():
            print(f"PLAN WAITING {m['goal']}: {d.name} has Codex's plan and is not agreed")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("new"); x.add_argument("goal"); x.add_argument("draft"); x.add_argument("--question"); x.add_argument("--because"); x.set_defaults(f=new)
    x = sp.add_parser("card"); x.add_argument("goal"); x.set_defaults(f=lambda a: print(card_ok(a.goal), end="") or 0)
    x = sp.add_parser("index"); x.add_argument("goal"); x.set_defaults(f=show_index)
    x = sp.add_parser("referee"); x.add_argument("id"); x.add_argument("--force", action="store_true"); x.set_defaults(f=referee)
    x = sp.add_parser("agree"); x.add_argument("id"); x.add_argument("by", choices=("codex", "referee", "user"))
    x.add_argument("words", nargs="?"); x.add_argument("--take", choices=("pi", "codex", "referee")); x.set_defaults(f=agree)
    x = sp.add_parser("check"); x.add_argument("kind", choices=tuple(FITS)); x.add_argument("file"); x.set_defaults(f=check)
    x = sp.add_parser("show"); x.set_defaults(f=show)
    x = sp.add_parser("valid"); x.add_argument("file"); x.set_defaults(f=valid)
    x = sp.add_parser("answered"); x.add_argument("id"); x.add_argument("words"); x.set_defaults(f=answered)
    a = ap.parse_args(argv)
    if not Path("CHARTER.md").is_file():
        die("run it from the project root (no CHARTER.md here)")
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
