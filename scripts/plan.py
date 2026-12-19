#!/usr/bin/env python3
"""Joint plans (PROCESS.md "Joint plan"): packs the blind packets, records the agreed plan, checks that a start comes
from it. It makes no choice: which plan is adopted is said by the caller, and a plan text is never the PI's own unless
the user said so. Run from the project root (kit.sh: plan / plan_referee call it).

  plan.py new <goal id> <pi draft.md> [--question f]   packet process/plans/<id>/; prints "<id> <tier> <why>"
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
          "knowledge/claims.jsonl", "knowledge/graveyard.jsonl", "knowledge/outcomes.jsonl", "knowledge/derivations.jsonl"),
         ("process/readings/*/reading.md", "process/derivations/*/derivation.md", "process/derivations/*/review_*.md",
          "process/notes/*/note.md", "process/grounding/*/grounding.md", "process/consults/*/answer.md",
          "experiments/E-*/results/probes/p*.md", "experiments/E-*/report.md", "experiments/E-*/audit_*.md",
          "scouts/*/gate_*.md", "scouts/*/dispositions.md"))
SHOWN = 120
# PROCESS.md "Portfolio", theory stop; plans made before this keep their steps
THEORY_SINCE = float(os.environ.get("KIT_THEORY_SINCE", 1797625800))       # 2026-12-19 05:30 KST
ROUTE_SINCE = float(os.environ.get("KIT_ROUTE_SINCE", 1797687000))        # 2026-12-19 22:30 KST: where an unmeasured end goes
THEORY_MAX = 3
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
        "note; a change of scope goes to the user in `ask:`")


def stop_text(goal: str) -> str:
    s = theory_stop(goal)
    return STOP.format(ids=", ".join(s[:4])) if s else ""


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


def first_ok(p: dict, goal: str, who: str) -> None:
    why = stop_text(goal) if p["steps"][0]["kind"] in ("scout", "derivation", "note") else ""
    if why:
        die(f"{who}: {why}")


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


def validate(p, who: str, fresh: bool = False) -> dict:
    """The form of a plan. fresh: a plan written after ROUTE_SINCE, which also says where an unmeasured end goes."""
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
        if fresh and s["kind"] in ("probe", "first_test", "idea") and not any(re.match(r"\W*not measured\b", str(b), re.I) and
                                                                      re.search(r"(?:->|→)\W*S\d+", str(b)) for b in br):
            die(f"{who} {s['id']}: add the branch 'not measured (<a failed check, the cap, a missing input, too imprecise>): <the repair or the "
                "cheaper fallback> -> S<k>': such an end is repaired inside the plan (once), it is no reason for a new plan")
        for b in br:
            # words around the target are fine ("-> record it and replan", 261219-0250); none, or two different ones, is not
            t = set(re.findall(r"(?<![A-Za-z0-9])(S\d+|replan|stop)(?![A-Za-z0-9])", re.split(r"->|→", str(b))[-1])) \
                if re.search(r"->|→", str(b)) else set()
            if len(t) != 1 or (min(t)[0] == "S" and min(t) not in ids):
                die(f"{who} {s['id']}: branch '{b}' leads to no step, replan or stop (one target after '->')")
    caps = p.get("caps")
    if not isinstance(caps, dict) or not all(isinstance(caps.get(k), int) for k in ("scouts", "derivations")):
        die(f"{who}: caps need whole numbers for scouts and derivations")
    return p


def plan_of(f: Path, who: str) -> dict:
    if not f.is_file() or not f.stat().st_size:
        die(f"{who}: {f} is missing or empty")
    return validate(block(f.read_text(errors="replace"), "plan"), who, f.stat().st_mtime >= ROUTE_SINCE)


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


def _new_evidence_since(t0: float) -> bool:
    for pat in ("process/readings/*/reading.md", "experiments/*/results/probes/p*.md", "experiments/*/report.md",
                "process/derivations/*/review_*.md", "process/ideas/*/select.md", "knowledge/outcomes.jsonl"):
        for f in Path().glob(pat):
            try:
                if f.stat().st_mtime > t0 and f.stat().st_size > 0:
                    return True
            except OSError:
                continue
    return False


def new(a) -> int:
    from watch import strategy_due
    draft = Path(a.draft)
    plan_of(draft, "your own plan (write it first: the two are blind to each other)")
    if a.question and not Path(a.question).is_file():
        die(f"question file {a.question} not found")
    if ideas_on():
        no_scout(plan_of(draft, "your own plan"), "your own plan")
    prev = agreed(a.goal)
    w, last = words(), max([meta(d).get("made", 0) for d in PLANS.glob("*/") if meta(d).get("goal") == a.goal] or [0])
    wait = w.stat().st_mtime + SETTLE - time.time()
    if w.name != "CHARTER.md" and time.time() - last < 3600 and w.stat().st_mtime > last and wait > 0:
        die(f"the user is still writing (last words under {SETTLE // 60} min old) and this goal was planned within the hour: plan once, "
            f"at {time.strftime('%H:%M', time.localtime(time.time() + wait + 60))}, with all their words; go on with other work")
    said = changed(prev[0][1], a.goal) if prev else set()
    try:
        replan_since = datetime.strptime(os.environ.get("REPLAN_SINCE", "2026-12-19 20:30 +0900"), "%Y-%m-%d %H:%M %z").timestamp()
    except ValueError:
        replan_since = float("inf")
    if (prev and not getattr(a, "force", False) and not a.question and not said
            and time.time() >= replan_since and time.time() - prev[0][0] < 3600 and not _new_evidence_since(prev[0][0])):
        mins = max(1, int((time.time() - prev[0][0]) // 60))
        die(f"no new result, reading, derivation or user direction since plan {prev[0][1].name} was agreed {mins} min ago: "
            "keep the current plan (or pass --force)")
    if not prev:
        tier, why = "astra", "first plan of this goal"
    elif "direction" in said:
        tier, why = "astra", f"the user's words changed this goal's direction ({words()})"
    elif strategy_due():
        tier, why = "astra", "three or more candidates closed since the last strategy review"
    elif a.question or "question" in said:
        tier, why = "sol-medium", "a question of the user"
    else:
        tier, why = "sol-low", "next plan inside a set direction"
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
    (d / "index.md").write_text(index(root))
    (d / "goal.md").write_text(f"Goal: {a.goal} (its text and criterion: CHARTER.md)\nPlan due because: {why}\nRoot folder: {root}\n"
                                 + ("Idea cycle: on (a new method comes from an `idea` step; no `scout` steps)\n" if ideas_on() else "")
                                 + (f"Theory stop: {stop_text(a.goal)}\n" if stop_text(a.goal) else ""))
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
    for n in ("CHARTER.md", "user_words.md", "directives.md", "question.md", "last_plan.md", "index.md", "goal.md"):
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
    if a.by != "user" and str(p.get("undecided", "none")).strip().lower() not in ("none", "", "null"):
        die(f"the referee left it to the user: {p['undecided']}")
    if a.by == "codex" and (d / "referee").exists():
        die("it went to a referee: adopt the referee's plan")
    if ideas_on(d):
        no_scout(p, f"the {take} plan")
    body = re.findall(r"```plan\s*\n.*?```", files[take].read_text(errors="replace"), re.S)[-1]
    by = f"user: \"{a.words.strip()}\" ({take} plan)" if a.by == "user" else f"{a.by} ({files[take]})"
    (d / "plan.md").write_text(f"# Plan {a.id}\nGoal: {m['goal']}\nAgreed: {by}\n\n{body}\n")
    m.update(agreed=time.time(), by=a.by, take=take, ask=asks(d / "referee.md", d / "codex.md", files["pi"]))
    (d / "meta.json").write_text(json.dumps(m))
    print(f"{a.id} in force for {m['goal']}: " + "; ".join(f"{s['id']} {s['kind']}: {s['does']}" for s in p["steps"]))
    if m["ask"]:
        print("ASK THE USER in this turn, merged into one plain question (already answered: plan.py answered "
              f"{a.id} \"<their words>\"):\n" + "\n".join(f"- {q}" for q in m["ask"]))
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
    if m.get("goal") and m.get("made", 0) >= THEORY_SINCE:
        first_ok(p, m["goal"], "the plan")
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
    if a.kind in ("scout", "derivation") and me.get("made", 0) >= THEORY_SINCE and me.get("by") != "user" and stop_text(me["goal"]):
        die(stop_text(me["goal"]))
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
    x = sp.add_parser("new"); x.add_argument("goal"); x.add_argument("draft"); x.add_argument("--question"); x.add_argument("--force", action="store_true"); x.set_defaults(f=new)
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
