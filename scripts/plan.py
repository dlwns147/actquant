#!/usr/bin/env python3
"""Joint plans (PROCESS.md "Joint plan"): packs the blind packets, records the agreed plan, checks that a start comes
from it. It makes no choice: which plan is adopted is said by the caller, and a plan text is never the PI's own unless
the user said so. Run from the project root (kit.sh: plan / plan_referee call it).

  plan.py new <goal id> <pi draft.md> [--question f]   packet process/plans/<id>/; prints "<id> <tier> <why>"
  plan.py referee <id>                                 packet <id>/referee/ with both plans, unnamed, in random order
  plan.py agree <id> codex | referee | user "<words>" [--take pi|codex|referee]     writes <id>/plan.md
  plan.py check <kind> <file>                          exit 1 and the reason when <file>'s `Plan step:` does not hold
  plan.py show                                         the plan in force per goal
  plan.py valid <file>                                 exit 1 and the reason when its plan block has a wrong form

Tier (the model is not the PI's choice): astra for the first plan of a goal, after a change of the user's words
(process/goal_sources.md) and when three candidates closed since the last strategy review; sol-medium when it answers a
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
KINDS = ("scout", "derivation", "note", "probe", "first_test", "prereg")
FITS = {"probe": ("probe", "first_test", "prereg"), "derivation": ("derivation",), "scout": ("scout",)}
INDEX = (("process/frontier.md", "process/findings.md", "process/observations.md", "process/theses.md",
          "knowledge/claims.jsonl", "knowledge/graveyard.jsonl", "knowledge/outcomes.jsonl", "knowledge/derivations.jsonl"),
         ("process/readings/*/reading.md", "process/derivations/*/derivation.md", "process/derivations/*/review_*.md",
          "process/notes/*/note.md", "process/grounding/*/grounding.md", "process/consults/*/answer.md",
          "experiments/E-*/results/probes/p*.md", "experiments/E-*/report.md", "experiments/E-*/audit_*.md",
          "scouts/*/gate_*.md", "scouts/*/dispositions.md"))
SHOWN = 120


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


def index(root: Path) -> str:
    out = ["# Records (newest first; paths under the root folder in goal.md)", ""]
    for p in INDEX[0]:
        f = root / p
        if f.is_file() and f.stat().st_size:
            n = sum(1 for _ in open(f, errors="replace"))
            out.append(f"- {p} ({n} lines): grep it")
    fs = []
    for g in INDEX[1]:
        fs += [Path(f) for f in glob.glob(str(root / g)) if os.path.getsize(f)]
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


def digest() -> str:
    return hashlib.sha256(words().read_bytes()).hexdigest()[:16]


def validate(p, who: str) -> dict:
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
    return validate(block(f.read_text(errors="replace"), "plan"), who)


def in_force(d: Path) -> dict:
    """An agreed plan passed the form check of its day: a later rule never refuses it (261219-0340)."""
    p = block((d / "plan.md").read_text(errors="replace"), "plan")
    return p if isinstance(p, dict) else die(f"{d}/plan.md has no readable ```plan block")


def new(a) -> int:
    from watch import strategy_due
    draft = Path(a.draft)
    plan_of(draft, "your own plan (write it first: the two are blind to each other)")
    if a.question and not Path(a.question).is_file():
        die(f"question file {a.question} not found")
    prev = agreed(a.goal)
    if not prev:
        tier, why = "astra", "first plan of this goal"
    elif prev[0][2].get("words") != digest():
        tier, why = "astra", f"the user's words changed ({words()})"
    elif strategy_due():
        tier, why = "astra", "three or more candidates closed since the last strategy review"
    elif a.question:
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
    (d / "goal.md").write_text(f"Goal: {a.goal} (its text and criterion: CHARTER.md)\nPlan due because: {why}\nRoot folder: {root}\n")
    shutil.copy("prompts/plan.md", d / "PROMPT.md")
    shutil.copy(draft, PLANS / f"{pid}.pi.md")
    (d / "meta.json").write_text(json.dumps({"goal": a.goal, "tier": tier, "why": why, "words": digest(), "made": time.time()}))
    print(pid, tier, why)
    return 0


def referee(a) -> int:
    d, r = PLANS / a.id, PLANS / a.id / "referee"
    pi, cx = PLANS / f"{a.id}.pi.md", d / "codex.md"
    plan_of(pi, "the PI's plan"); plan_of(cx, "Codex's plan")
    if r.exists():
        die(f"{a.id} already went to a referee: adopt its plan or ask the user")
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
        take = a.take or ("referee" if files["referee"].is_file() else "codex")
    elif a.take:
        die("--take goes with the user's words only: a plan the PI wrote runs only by the referee's or the user's word")
    p = plan_of(files[take], f"the {take} plan")
    if a.by != "user" and str(p.get("undecided", "none")).strip().lower() not in ("none", "", "null"):
        die(f"the referee left it to the user: {p['undecided']}")
    if a.by == "codex" and (d / "referee").exists():
        die("it went to a referee: adopt the referee's plan")
    body = re.findall(r"```plan\s*\n.*?```", files[take].read_text(errors="replace"), re.S)[-1]
    by = f"user: \"{a.words.strip()}\" ({take} plan)" if a.by == "user" else f"{a.by} ({files[take]})"
    (d / "plan.md").write_text(f"# Plan {a.id}\nGoal: {m['goal']}\nAgreed: {by}\n\n{body}\n")
    m.update(agreed=time.time(), by=a.by, take=take)
    (d / "meta.json").write_text(json.dumps(m))
    print(f"{a.id} in force for {m['goal']}: " + "; ".join(f"{s['id']} {s['kind']}: {s['does']}" for s in p["steps"]))
    return 0


def line_of(f: Path) -> str:
    m = re.search(r"^\W*Plan step:\s*(.*)$", f.read_text(errors="replace"), re.M) if f.is_file() else None
    return m.group(1).strip() if m else ""


def names(s: str, pid: str) -> bool:
    return bool(re.search(rf"(?<![\w.-]){re.escape(pid)}(?![\w.-])", s))


def uncovered(pid: str, since: float) -> Path | None:
    """A reading newer than the plan that says the result fits none of its branches."""
    for f in sorted(Path("process/readings").glob("*/reading.md")):
        if f.stat().st_mtime >= since:
            for m in re.finditer(r"^\s*plan:\s*(.*)$", f.read_text(errors="replace"), re.M):
                if names(m.group(1), pid) and re.search(r"\buncovered\b", m.group(1)):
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
        if not re.search(r"[\"“'][^\"”']{4,}[\"”']", s):
            die("'Plan step: user' quotes the user's words")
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
    if step["kind"] not in FITS[a.kind] and not gate:
        die(f"{pid} {sid} is a {step['kind']} step, not a {a.kind}")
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
                to = re.findall(r"(?:->|→)\s*(S\d+|replan|stop)\b", pl)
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
    for d in sorted(PLANS.glob("*/")):
        m = meta(d)
        if m and not m.get("agreed") and (d / "codex.md").is_file():
            print(f"PLAN WAITING {m['goal']}: {d.name} has Codex's plan and is not agreed")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("new"); x.add_argument("goal"); x.add_argument("draft"); x.add_argument("--question"); x.set_defaults(f=new)
    x = sp.add_parser("referee"); x.add_argument("id"); x.set_defaults(f=referee)
    x = sp.add_parser("agree"); x.add_argument("id"); x.add_argument("by", choices=("codex", "referee", "user"))
    x.add_argument("words", nargs="?"); x.add_argument("--take", choices=("pi", "codex", "referee")); x.set_defaults(f=agree)
    x = sp.add_parser("check"); x.add_argument("kind", choices=tuple(FITS)); x.add_argument("file"); x.set_defaults(f=check)
    x = sp.add_parser("show"); x.set_defaults(f=show)
    x = sp.add_parser("valid"); x.add_argument("file"); x.set_defaults(f=lambda a: plan_of(Path(a.file), "the plan") and 0)
    a = ap.parse_args(argv)
    if not Path("CHARTER.md").is_file():
        die("run it from the project root (no CHARTER.md here)")
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
