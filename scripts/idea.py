#!/usr/bin/env python3
"""Idea cycle (PROCESS.md "Step 1: Idea cycle"): packs the calls, writes the trial brief from the selection, and refuses a run of a
method that was not selected. It makes no choice: the remedies come from two blind authors, the selection from a referee. On only where
kit.json has `"idea_cycle": "<YYYY-MM-DD HH:MM +0900>"` (starts and plans after that time). Run from the project root;
scripts/idea_cycle.sh calls new / pack / trial.

  idea.py new <plan id> S<k>            process/ideas/<id>/ for that `idea` step of an agreed plan; prints <id>
  idea.py again <id>                    process/ideas/<id>-2/: the authors read the trial's result, one changed remedy each; once
  idea.py pack <id> evidence|check|author|invent|select | advance <reading.md>
  idea.py remedies <id> claude|codex    exit 1 and the reason when that author's remedies have a wrong form
  idea.py valid <id>                    exit 1 and the reason when the referee's selection breaks a rule
  idea.py selector <id> [--used M --skipped "M why; ..."]   the selectors in turn (sol, sonnet, gemini by the cycle's turn); with
                                        --used, record who selected in selector.json
  idea.py trial <id>                    trial.md, the fixed part of the brief
  idea.py brief <id> <exec_pN.PROMPT.md> [operations.md]   the brief: trial.md, your operations, the executor prompt
  idea.py new <plan> <S> ["<search>: <file newer than it>: <the premise it changes>"]   (the last, after a search that passed nothing)
  idea.py check <brief | prereg.md>     exit 1 and the reason when the run may not start
  idea.py refresh <id>                  the user's words changed since the cycle began: new words and card in, the selection again
  idea.py show                          the cycles and their state"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plan  # noqa: E402
from candidates import block, fields  # noqa: E402

IDEAS = Path("process/ideas")
STALE_SINCE = float(os.environ.get("KIT_STALE_SINCE", 1797716400))   # 2026-12-20 06:40 KST: cycles made since then are checked
WHY_OUT = ("unchanged", "repeat", "infeasible")
WHY_NUM = ("below_incumbent", "under_ceiling", "unresolvable")     # numeric reasons (user 12-20): a cited file:line each
SELECTORS = ("sol", "sonnet")         # the selection rotates by the cycle's turn (user 12-20); Gemini out of it for now (user 12-20, quota)
REC = {"sol": "jsonl", "sonnet": "json", "gemini": "json"}
CITE = re.compile(r"([\w./-]+\.(?:md|json|jsonl|csv|txt|py|yaml)):(\d+)")
NEED = ("cause", "changed_choice", "incumbent_choice", "example", "predicted", "rival_predicts", "falsifier", "nearest_method",
        "control", "cost")
TRIAL = ("question", "metric", "margin", "incumbent", "arms", "controls", "units", "reserved", "precision", "budget", "stop_if",
         "analysis", "prediction", "contribution")
METHOD = ("add 'Method: selected process/ideas/<id>' (the trial or a prereg of a remedy the idea cycle selected), or 'Method: unchanged — "
          "<the existing method(s), run as published or as recorded, file>; <what the number decides>'. A run that changes a method "
          "starts from an idea cycle (PROCESS.md 'Step 1: Idea cycle')")


def die(msg: str):
    sys.exit(f"idea: {msg}")


def flat(s) -> str:
    return " ".join(str(s).split())


def cycle(i: str) -> Path:
    d = IDEAS / Path(i).name
    return d if (d / "start.md").is_file() else die(f"no idea cycle {d}")


def remedies(f: Path) -> list:
    """The remedies of one author's answer; exits when a field is missing."""
    p = block(f.read_text(errors="replace"), "remedies") if f.is_file() else None
    rs = p.get("remedies") if isinstance(p, dict) else None
    if not isinstance(rs, list) or not all(isinstance(r, dict) for r in rs):
        die(f"{f} has no readable ```remedies block")
    second = f.parent.name.endswith("-2")
    if len(rs) > (1 if second else 2):
        die(f"{f}: {'at most one changed remedy' if second else 'at most two remedies'}, not {len(rs)}")
    for r in rs:
        miss = [k for k in NEED if not r.get(k)]
        if miss:
            die(f"{f}: a remedy lacks {', '.join(miss)}")
    return rs


def common(d: Path, to: Path) -> None:
    to.mkdir(parents=True, exist_ok=True)
    for n in ("CHARTER.md", "user_words.md", "goal_card.md", "directives.md", "goal.md", "index.md", "evidence.md", "before.md", "result.md", "disputes.md"):
        if (d / n).is_file():
            shutil.copy(d / n, to / n)


def make(i: str, step: str, goal: str, does: str, changed: str = "") -> Path:
    import subprocess
    d = IDEAS / i
    if d.exists():
        die(f"{d} exists: run `bash scripts/idea_cycle.sh {i}` again to go on with it")
    d.mkdir(parents=True)
    (d / "start.md").write_text(f"Plan step: {step}\n" + (f"Changed since {changed}\n" if changed else ""))   # after a search that passed nothing
    r = subprocess.run([sys.executable, str(HERE / "plan.py"), "check", "idea", str(d / "start.md")], capture_output=True, text=True)
    if r.returncode:
        shutil.rmtree(d)
        sys.exit(r.stderr.strip())
    shutil.copy("CHARTER.md", d)
    if plan.words().name != "CHARTER.md":
        shutil.copy(plan.words(), d / "user_words.md")
    if plan.card(goal):
        (d / "goal_card.md").write_text(plan.card(goal))
    if Path("process/disputes.md").is_file():
        shutil.copy("process/disputes.md", d / "disputes.md")
    r = subprocess.run([sys.executable, str(HERE / "directives.py"), "every"], capture_output=True, text=True)
    (d / "directives.md").write_text(r.stdout if r.returncode == 0 else "(none)\n")
    (d / "index.md").write_text(plan.index(Path.cwd().resolve()))
    m = re.match(r"`?([\w.-]+)`?[\s/]+S\d+", step)
    pf = plan.PLANS / m.group(1) / "plan.md" if m else None
    pb = block(pf.read_text(errors="replace"), "plan") if pf and pf.is_file() else None
    ms = " ".join(str(pb.get("measures") or "").split()) if isinstance(pb, dict) else ""
    (d / "goal.md").write_text(f"Goal: {goal} (its text and criterion: CHARTER.md; the user's own words: user_words.md)\n"
                               f"The plan step this cycle serves: {does}\n"
                               + (f"The plan's measures (the trial scores these, not another benchmark of the goal card; 261220-1149): {ms}\n" if ms else "")
                               + f"Root folder: {Path.cwd().resolve()}\n")
    return d


def new(pid: str, sid: str, changed: str = "") -> int:
    p = plan.in_force(plan.PLANS / pid) if (plan.PLANS / pid / "plan.md").is_file() else die(f"{pid} is not an agreed plan")
    twin = [f.parent.name for f in IDEAS.glob("*/start.md") if re.search(rf"^Plan step: {re.escape(pid)} {sid}\s*$", f.read_text(), re.M)]
    if twin:
        die(f"{pid} {sid} already has the cycle {twin[0]}: one cycle per step")
    does = next((s.get("does", "") for s in p["steps"] if s["id"] == sid), "")
    print(make(f"{pid}-{sid}", f"{pid} {sid}", plan.meta(plan.PLANS / pid).get("goal", ""), does, changed).name)
    return 0


def trial_runs(d: Path) -> list:
    """(brief, its result file) of every run of this selection."""
    return [(b, b.parent.parent / "results/probes" / f"{b.name.split('.')[0][5:]}.md") for b in sorted(Path("experiments").glob(
        "*/calls/exec_p*.PROMPT.md")) if f"Basis: selection {d.as_posix()}\n" in b.read_text(errors="replace")]


def gemini_enabled(role: str = "idea_author", second: bool = False) -> bool:
    if os.environ.get("KIT_NO_GEMINI"):                                # idea_cycle.sh: not installed, not logged in or capped
        return False
    try:
        cfg = json.loads(Path("kit.json").read_text()).get("gemini") or {}
    except (OSError, ValueError):
        cfg = {}
    if not isinstance(cfg, dict) or cfg.get("on") is not True:         # off unless asked for (user 12-20, quota; kit.sh gcap)
        return False
    if second:
        r2 = cfg.get("round2", True)
        if not r2 or (isinstance(r2, str) and r2.strip().lower() in ("", "false", "0", "none")):
            return False
    if role == "idea_author" and not Path("prompts/idea_author_onecall.md").is_file():
        return False
    roles = cfg.get("roles")
    return roles is None or role in roles


def author_names(d: Path) -> list[str]:
    base = ["claude", "codex"]
    if gemini_enabled("idea_author", second=d.name.endswith("-2")) or (d / "gemini.md").is_file():
        base.append("gemini")
    return base


def again(i: str) -> int:
    d = cycle(i)
    if d.name.endswith("-2"):
        die("one revision only: more needs a new plan")
    why = verify(d)
    if why:
        die(why)
    res = [r for _, r in trial_runs(d) if r.is_file() and r.stat().st_size]
    if not res:
        die(f"no result of {d.name}'s trial yet (experiments/<E>/results/probes/pN.md)")
    last = max(res, key=lambda f: (f.stat().st_mtime, f.name))         # the scoring ran on after the call ended (261219-2323)
    text = last.read_text(errors="replace")
    state = re.findall(r"^\W*status:\W*(\w+)", text, re.M | re.I)
    if state and state[-1].lower() in ("launched", "prepared") and not re.search(r"^## Scored result\b[^\n]*\n(?:(?!## )[^\n]*\n)*?[^\n#]*\d", text + "\n", re.M):
        die(f"{last} ends `status: {state[-1].lower()}` without scores: the authors would not see the trial's result. Write the locked "
            "analysis' output into it under `## Scored result` first")
    e = IDEAS / f"{d.name}-2"
    if e.exists():
        die(f"{e} exists")
    e.mkdir()
    for n in ("start.md", "CHARTER.md", "user_words.md", "goal_card.md", "directives.md", "goal.md", "index.md", "evidence.md"):
        if (d / n).is_file():
            shutil.copy(d / n, e / n)
    (e / "result.md").write_text("\n\n".join(f"# {f}\n{f.read_text(errors='replace')}" for f in res))
    sheets = [f"{s}.md" for s in sorted(json.loads((d / "authors.json").read_text()))]
    (e / "before.md").write_text("# The first round\n" + "\n".join((d / n).read_text() for n in (*sheets, "trial.md")))
    print(e.name)
    return 0


def pack(i: str, stage: str, reading: str = "") -> int:
    d = cycle(i)
    if stage in ("evidence", "check"):
        P = d / f"pk_{stage}"
        common(d, P)
        shutil.copy("prompts/idea_evidence.md", P / "PROMPT.md")
        if stage == "check":
            shutil.copy(d / "evidence_draft.md", P / "evidence_draft.md")
    elif stage == "author":                                   # all active authors get the same files
        names = author_names(d)
        turn = angles(d, names)
        for m in names:
            common(d, d / f"pk_{m}")
            (d / f"pk_{m}" / "angle.md").write_text(angle(turn[m]))
            if m == "gemini" and Path("prompts/idea_author_onecall.md").is_file():
                shutil.copy("prompts/idea_author_onecall.md", d / f"pk_{m}" / "PROMPT.md")
            else:
                shutil.copy("prompts/idea_explain.md", d / f"pk_{m}" / "PROMPT.md")
                (d / f"pk_{m}" / "stage2").mkdir(exist_ok=True)
                shutil.copy("prompts/idea_invent.md", d / f"pk_{m}" / "stage2/PROMPT.md")
    elif stage == "invent":                                   # a thread that cannot be resumed: the same prompt, with its own causes
        targets = [reading] if reading in ("claude", "codex", "gemini") else author_names(d)
        for m in targets:
            if (d / f"{m}_1.md").is_file():
                shutil.copy(d / f"{m}_1.md", d / f"pk_{m}" / "stage2/my_causes.md")
                if (d / f"pk_{m}" / "angle.md").is_file():
                    shutil.copy(d / f"pk_{m}" / "angle.md", d / f"pk_{m}" / "stage2/angle.md")
                common(d, d / f"pk_{m}" / "stage2")
    elif stage == "select":
        P = d / "pk_select"
        common(d, P)
        if not (d / "authors.json").is_file():
            ab = [m for m in ("claude", "codex", "gemini") if (d / f"{m}.md").is_file()] or ["claude", "codex"]
            random.shuffle(ab)
            (d / "authors.json").write_text(json.dumps(dict(zip("ABC"[:len(ab)], ab))))
        who = json.loads((d / "authors.json").read_text())
        for s in sorted(who):
            text = sheet(d, s, who[s])
            (d / f"{s}.md").write_text(text)
            (P / f"{s}.md").write_text(text)
        shutil.copy("prompts/idea_select.md", P / "PROMPT.md")
    elif stage == "advance":
        if verify(d):
            die(verify(d))
        f = Path(reading)                                     # the reader names the winner, not the PI
        if not f.is_file() or flat(said_by_call(f.with_suffix(".jsonl"))) != flat(f.read_text(errors="replace")):
            die("name the trial's Result reading (process/readings/<id>/reading.md, with its call record reading.jsonl)")
        line = flat((block(f.read_text(errors="replace"), "result_reading") or {}).get("winner", "none"))
        m = re.match(r"(?:process/ideas/)?([\w.-]+)\s+([ABC][12])\s*:\s*\S", line)
        if not m or m.group(1) != d.name or m.group(2) not in selection(d)["chosen"]:
            die(f"{f} names no winner of {d.name} (winner: {line})")
        w = m.group(2)
        (d / "winner.md").write_text(f"{w}: {line.split(':', 1)[1].strip()}; {f}\n")
        P = d / "pk_advance"
        common(d, P)
        (P / "remedy.md").write_text(f"## {w}\n" + fields(dict(remedies_by_id(d))[w]) + "\n\n# Result\n" + (d / "winner.md").read_text())
        shutil.copy("prompts/idea_advance.md", P / "PROMPT.md")
        author = json.loads((d / "authors.json").read_text())[w[0]]
        print("claude" if author == "codex" else "codex")     # another model judges
    else:
        die(f"no stage {stage}")
    return 0


ANGLES = ("decision", "design", "outside")
TURN = {"codex": 0, "claude": 1, "gemini": 2}


def angles(d: Path, names: list) -> dict:
    """{author: its angles}: they move one author on with every cycle, and every fourth cycle has none, so a model is not judged by
    its angle and the angles are judged against free writing (user 12-19). Kept in angles.json; a second round keeps the first's."""
    f, first = d / "angles.json", IDEAS / d.name.removesuffix("-2") / "angles.json"
    old = next((json.loads(x.read_text()) for x in (f, first) if x.is_file()), None)
    n = old["turn"] if old else sum(1 for x in IDEAS.glob("*/angles.json") if not x.parent.name.endswith("-2"))
    if n % 4 == 3:
        out = {m: ["free"] for m in names}
    else:
        of = lambda m: ANGLES[(n % 4 + TURN[m]) % 3]
        out = {m: [of(m)] for m in names}
        if "gemini" not in names:                             # its angle is Opus's second remedy
            out["claude"].append(of("gemini"))
    f.write_text(json.dumps({"turn": n, "angles": out}) + "\n")
    return out


def angle(mine: list) -> str:
    """The text of an author's angles (prompts/idea_angles.md)."""
    f = Path("prompts/idea_angles.md")
    part = dict(re.findall(r"^## (\w+)\n(.*?)(?=^## |\Z)", f.read_text(), re.M | re.S)) if f.is_file() else {}
    head = "Your first remedy takes the first angle, your second the second.\n\n" if len(mine) > 1 else ""
    return head + "\n".join(part.get(k, "").strip() + "\n" for k in [*mine, "all"])


def sheet(d: Path, s: str, who: str) -> str:
    return "\n\n".join(f"## {s}{n}\n{fields(r)}" for n, r in enumerate(remedies(d / f"{who}.md"), 1)) + "\n"


def remedies_by_id(d: Path) -> list:
    who = json.loads((d / "authors.json").read_text())
    return [(f"{s}{n}", r) for s in sorted(who) for n, r in enumerate(remedies(d / f"{who[s]}.md"), 1)]


def cite_error(d: Path, ev: str) -> str:
    """Empty when the evidence cites a file:line that exists (in the cycle's folder or under the project root) and holds a number."""
    got = CITE.findall(ev)
    if not got:
        return "cite the record it rests on as file:line"
    for name, line in got:
        f = next((x for x in (d / name, d / "pk_select" / name, Path(name)) if x.is_file()), None)
        if f is None:
            return f"{name} is not in the packet or the project"
        n = len(f.read_text(errors="replace").splitlines())
        if not 1 <= int(line) <= n:
            return f"{name}:{line}: the file has {n} lines"
    return "" if re.search(r"\d", CITE.sub("", ev)) else "give the numbers it compares"


def selectors(d: Path) -> list:
    """The selectors in turn, first the one due by the cycle's turn (angles.json; a second round keeps the first's)."""
    f, first = d / "angles.json", IDEAS / d.name.removesuffix("-2") / "angles.json"
    n = next((json.loads(x.read_text())["turn"] for x in (f, first) if x.is_file()), 0)
    return [SELECTORS[(n + k) % len(SELECTORS)] for k in range(len(SELECTORS))]


def selector(i: str, used: str = "", skipped: str = "") -> int:
    d = cycle(i)
    order = selectors(d)
    if not used:
        print(" ".join(order))
        return 0
    if used not in (*SELECTORS, "gemini"):
        die(f"--used {used}: one of {', '.join(SELECTORS)}")
    (d / "selector.json").write_text(json.dumps({"due": order[0], "used": used, "skipped": skipped.strip()}) + "\n")
    return 0


def selected_by(d: Path) -> str:
    try:
        return json.loads((d / "selector.json").read_text())["used"]
    except (OSError, ValueError, KeyError):
        return "sol"                                                  # before 12-20 sol selected every cycle


def selection(d: Path) -> dict:
    """The referee's selection, checked against the rules it was given; exits with every form error at once."""
    f = d / "select.md"
    p = block(f.read_text(errors="replace"), "selection") if f.is_file() else None
    if not isinstance(p, dict):
        die(f"{f} has no ```selection block")
    ids = [i for i, _ in remedies_by_id(d)]
    slots = max(2, len(json.loads((d / "authors.json").read_text())))
    out, errs, new = {}, [], (d / "selector.json").is_file()            # a cycle selected by the rotation (user 12-20)
    why_ok = WHY_OUT + (WHY_NUM if new else ())
    for x in p.get("excluded") or []:
        if not isinstance(x, dict) or x.get("id") not in ids or x.get("reason") not in why_ok or len(flat(x.get("evidence", ""))) < 10:
            errs.append(f"excluded: each needs an id, a reason ({' | '.join(why_ok)}) and its evidence: {x}")
            continue
        if x["reason"] in WHY_NUM:
            bad = cite_error(d, flat(x["evidence"]))
            if bad:
                errs.append(f"excluded {x['id']} ({x['reason']}): {bad}")
                continue
        out[x["id"]] = x["reason"]
    same = p.get("same") or []
    same_ok = isinstance(same, list) and all(isinstance(g, list) and all(isinstance(x, str) for x in g) and set(g) <= set(ids) for g in same)
    if not same_ok:
        errs.append("same: lists of remedy ids")
        same = []
    left, raw_ch = [i for i in ids if i not in out], p.get("chosen") or []
    if not isinstance(raw_ch, list) or not all(isinstance(i, str) and i for i in raw_ch):
        errs.append(f"chosen {raw_ch}: list of non-empty remedy ids from ({', '.join(left) or 'none'})")
        ch = []
    else:
        ch = raw_ch
        if not set(ch) <= set(left) or len(set(ch)) != len(ch) or len(ch) > slots:
            errs.append(f"chosen {ch}: at most {slots} of the remedies left ({', '.join(left) or 'none'})")
        if any(len(set(g) & set(ch)) > 1 for g in same):
            errs.append("chosen holds the same intervention twice")
        can = [i for i in left if i not in ch and not any(i in g and set(g) & set(ch) for g in same)]  # what else could take a slot
        why = {x.get("id") for x in p.get("left_out") or [] if isinstance(x, dict) and len(flat(x.get("arithmetic", ""))) >= 10}
        if new:                                                     # no arm per author; every remedy accounted for
            if len(ch) < slots and [i for i in can if i not in why]:
                errs.append(f"a slot is empty while {', '.join(i for i in can if i not in why)} is left (choose it, exclude it for a listed reason, or left_out with the budget's arithmetic)")
            elif [i for i in can if i not in why]:
                errs.append(f"left_out: [{{id, arithmetic}}] for {', '.join(i for i in can if i not in why)} (every slot is taken: say so)")
        elif left and len(ch) < 2 and can:
            errs.append(f"a slot is empty while {', '.join(can)} is left")
    t = p.get("trial")
    if ch:
        miss = [k for k in TRIAL if not (isinstance(t, dict) and t.get(k))]
        if miss:
            errs.append(f"trial lacks {', '.join(miss)}")
        if isinstance(t, dict) and t.get("prediction") and not re.search(r"\bvs\.?\s", flat(t["prediction"])):
            errs.append("trial.prediction: '<ours> vs <the strongest existing method>' (must contain 'vs')")
        if isinstance(t, dict) and t.get("contribution") and not re.match(r".{10,}\bvs\.?\s+\S", flat(t["contribution"])):
            errs.append("trial.contribution: '<what the remedies decide differently> vs <the closest existing method>' (must contain 'vs')")
        if len(p.get("decision") or []) < 2:
            errs.append("decision: at least two outcomes, each '<outcome> -> <what follows>'")
    if errs:
        die("; ".join(errs))
    return p


PLAN_LINE = ("Plan: build and preflight the selected remedies in resumable stages, then run every arm on the same units for the goal's final "
             "score in one comparison call")
OPS_LINE = ("Operations below say where and how to run. They never change the arms, controls, units, metric or rules above. Missing remedy code "
            "and intermediate inputs are work to do: build them; look on every site of process/sites.md before calling an input unavailable. "
            "Stop and report only a conflict with the text above, a demonstrated infeasibility, an exhausted limit or a triggered Stop if.")
OLD_LINES = {"Plan: the goal's final score of every arm on the same units, in this one call": PLAN_LINE,    # before 261220-1419
             "Operations below say where and how to run. They never change the arms, controls, units, metric or rules above; on a conflict, or when a "
             "remedy cannot be built as written, stop and report it.": OPS_LINE}


def _old(t: str) -> str:
    """A trial text written before 12-20 also held three form lines, and an "Already measured" line after one of them; one before 261220-1419
    said 'in this one call' and stopped when a remedy could not be built as written."""
    for a, b in OLD_LINES.items():
        t = t.replace(a, b)
    return re.sub(r"^(Feeds: not math — a scored trial|Grounding: |Advances: ).*\n", "", t, flags=re.M)


def trial_text(d: Path) -> str:
    p, t = selection(d), None
    t = p["trial"]
    rs = dict(remedies_by_id(d))
    g = lambda k: flat(t[k])
    return "\n".join([
        f"# Trial of {d.as_posix()} (fixed text, written by scripts/idea.py from the selection: never edit it)", "",
        f"Basis: selection {d.as_posix()}", f"Method: selected {d.as_posix()}", plan_line(d),
        f"Question: {g('question')}", f"Goal metric: {g('metric')}; useful margin {g('margin')}", f"Contrast: {g('arms')}",
        f"Reference: {g('incumbent')}", f"Controls: {g('controls')}", f"Units: {g('units')}; untouched, never read here: {g('reserved')}",
        f"Precision: {g('precision')}", f"Budget: {g('budget')}", f"Prediction: {g('prediction')}",
        f"Contribution: new — {g('contribution')}; source: {(d / 'select.md').as_posix()}", f"Stop if: {g('stop_if')}",
        f"Analysis: {g('analysis')}", f"Derivation: none — the remedies' causes and equations are below and in {d.as_posix()}",
        f"Already measured: {(d / 'evidence.md').as_posix()}, failed attempts",
        PLAN_LINE, "",
        "Winner: a remedy advances only when its paired gain over the incumbent exceeds the useful margin and two paired standard errors "
        "and it meets every constraint; two that do and lie within two paired standard errors of each other: the cheaper; none: the "
        "incumbent stays. Report each arm's score, the paired differences with their standard errors, and 12 paired outputs.", "",
        "Decision:", *[f"- {flat(x)}" for x in p["decision"]], "",
        *[f"## Remedy {i}\n{fields(rs[i])}\n" for i in p["chosen"]],
        OPS_LINE, "<!-- end of the fixed text -->", ""])


def plan_line(d: Path) -> str:
    return re.search(r"^Plan step: .*$", (d / "start.md").read_text(), re.M).group(0)


def said_by_call(f: Path) -> str:
    """The last message in a call's own record: a Codex .jsonl, Claude .json, or Gemini .json receipt."""
    out = ""
    if f.suffix == ".json":
        try:
            t = f.read_text(errors="replace")
        except OSError:
            return ""
        try:
            j = json.loads(t)
            return str(j.get("result") or j.get("response") or "")
        except (ValueError, AttributeError):
            for ln in t.splitlines():
                try:
                    x = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(x, dict) and (x.get("response") or x.get("result")):
                    out = str(x.get("response") or x.get("result") or "")
            return out
    for ln in open(f, errors="replace") if f.is_file() else []:
        if '"agent_message"' in ln:
            try:
                out = json.loads(ln)["item"]["text"]
            except (ValueError, KeyError, TypeError):
                continue
    return out


def started(d: Path) -> list:
    """The briefs of this selection whose executor call began (its receipt exists)."""
    return [b for b, _ in trial_runs(d) if (b.parent / (b.name.split(".")[0] + ".jsonl")).exists()]


def stale(d: Path) -> list:
    """The user's words for this cycle's goal (an answer or a direction; not a question or how to work) added since the cycle copied
    them; [] for a cycle made before STALE_SINCE (user 12-20: E-0537's brief kept 'margin unknown' after the user set +3 pp)."""
    old = d / "user_words.md"
    if not old.is_file() or plan.words().name == "CHARTER.md" or (d / "start.md").stat().st_mtime < STALE_SINCE:
        return []
    m = re.search(r"^Goal:\s*(\S+)", (d / "goal.md").read_text(errors="replace"), re.M) if (d / "goal.md").is_file() else None
    goal, had, out = (m.group(1).lower() if m else ""), set(plan.entries(old)), []
    for e in plan.entries(plan.words()):
        if e in had:
            continue
        k = re.search(r"\[for:\s*([^;\]]+);\s*([^\]]+)\]\W*$", e, re.I)
        if k and not ({goal, "all"} & set(re.split(r"[,\s]+", k.group(1).strip().lower()))):
            continue
        if k and re.match(r"\s*(question|how to work)\b", k.group(2), re.I):
            continue
        out.append(e)
    return out


def refresh(i: str) -> int:
    """New user words and card into the cycle; the selection (and its trial) is asked again on them; the authors' remedies stay."""
    d = cycle(i)
    new = stale(d)
    if not new:
        die(f"{d}: no new words of the user for its goal")
    if started(d):
        die(f"{d}: its trial already runs ({started(d)[0]}): the new words go to that run's reading and the next plan")
    shutil.copy(plan.words(), d / "user_words.md")
    m = re.search(r"^Goal:\s*(\S+)", (d / "goal.md").read_text(errors="replace"), re.M)
    if m and plan.card(m.group(1)):
        (d / "goal_card.md").write_text(plan.card(m.group(1)))
    old = d / f"stale_{datetime.now().strftime('%m%d-%H%M')}"
    old.mkdir(exist_ok=True)
    for x in [*d.glob("select*"), d / "trial.md", d / "cycle.done", d / "pk_select", *(b for b, _ in trial_runs(d))]:
        if x.exists() and x != old:
            shutil.move(str(x), str(old / (x.name if x.parent == d else f"{x.parts[1]}_{x.name}")))
    print(f"{d}: {len(new)} new entries in; the earlier selection is in {old}; `idea_go {i}` asks the selection again")
    return 0


def verify(d: Path) -> str:
    """Empty when the cycle's selection is the referee's own answer on the authors' own remedies, unchanged."""
    if not (d / "start.md").is_file():
        return f"{d} is no idea cycle"
    new = stale(d)
    if new and not started(d):
        return (f"{d}: the user's words for its goal changed since the cycle began ({len(new)} new, first: {new[0][:160]}): the trial "
                f"would carry the old criteria: `idea_refresh {d.name}` (the selection again on the new words; the remedies stay)")
    try:
        who = json.loads((d / "authors.json").read_text())
    except (OSError, ValueError) as e:
        return f"{d}: missing or unreadable authors.json ({e})"
    if not isinstance(who, dict) or set(who) not in ({"A", "B"}, {"A", "B", "C"}):
        return f"{d}: authors.json keys must be AB or ABC"
    vals = list(who.values())
    if len(set(vals)) != len(vals) or not ({"claude", "codex"} <= set(vals) <= {"claude", "codex", "gemini"}):
        return f"{d}: authors.json values must be unique claude, codex (and optional gemini)"
    rec_ext = {"claude": "json", "codex": "jsonl", "gemini": "json"}
    need = [(m, rec_ext[m]) for m in sorted(set(vals))] + [("select", REC.get(selected_by(d), "jsonl"))]
    for n, rec in need:
        if not (d / f"{n}.md").is_file() or flat(said_by_call(d / f"{n}.{rec}")) != flat((d / f"{n}.md").read_text(errors="replace")):
            return f"{d}/{n}.md is not what that call answered ({n}.{rec})"
    try:
        if any((d / f"{s}.md").read_text() != sheet(d, s, who[s]) for s in sorted(who)):
            return f"{d}: author sheets do not match the authors' remedies"
        if not selection(d).get("chosen"):
            return f"{d}: nothing was selected"
        if not (d / "trial.md").is_file() or _old((d / "trial.md").read_text()) != trial_text(d):
            return f"{d}/trial.md is not the text of the selection"
    except (OSError, SystemExit) as e:
        return str(e)
    return ""


def trial(i: str) -> int:
    d = cycle(i)
    if not selection(d).get("chosen"):
        (d / "trial.md").unlink(missing_ok=True)                     # nothing chosen: no trial of an earlier answer stays
    else:
        (d / "trial.md").write_text(trial_text(d))
        why = verify(d)
        if why:
            die(why)
    return 0


def brief(i: str, out: str, ops: str | None) -> int:
    d, f = cycle(i), Path(out)
    why = verify(d)
    if why:
        die(why)
    if f.exists():
        die(f"{f} exists")
    ex = re.fullmatch(r"experiments/([^/]+)/calls/exec_p\d+\.PROMPT\.md", f.as_posix()) or die("the brief is experiments/<E>/calls/exec_pN.PROMPT.md")
    f.parent.mkdir(parents=True, exist_ok=True)
    ep = Path("prompts/executor_probe.md") if Path("prompts/executor_probe.md").is_file() else Path("prompts/executor.md")
    pre = ("Preflight: first stage — one unit of every arm through the whole path to the final score, on the machine and environment of the run; "
           "deployment conditions do not stop it\n")
    f.write_text((d / "trial.md").read_text() + "\n## Operations\n" + pre + (Path(ops).read_text() if ops else "(add: the `Resources:` line, start from, paths, GPUs, site notes)\n")
                 + "\n---\n" + ep.read_text().replace("{E}", ex.group(1)))
    print(f"{f} written; start it with ex")
    return 0


def since() -> float:
    """When this project's idea cycle began, 0 when it is off."""
    try:
        v = json.loads(Path("kit.json").read_text()).get("idea_cycle")
        return datetime.strptime(v, "%Y-%m-%d %H:%M %z").timestamp() if v else 0
    except FileNotFoundError:
        return 0
    except (ValueError, TypeError):
        return die("kit.json idea_cycle must look like \"2026-12-19 20:00 +0900\"")


def check(f: Path) -> str:
    """Why this brief or prereg may not start, or empty."""
    text, t0 = f.read_text(errors="replace"), since()
    ref = re.search(r"^\W*(?:Basis:\s*selection|Method:\s*selected)\s+`?(\S+?)[`;,.]?(?:\s|$)", text, re.M)
    if not ref and (not t0 or f.stat().st_mtime < t0):
        return ""
    step, retry = plan.line_of(f), re.search(r"^\W*Basis:\s*retry\s+(\S+)", text, re.M)
    if ref:
        d = IDEAS / Path(ref.group(1)).name
        why = verify(d)
        if why:
            return why
        if f.name == "prereg.md":
            a = block((d / "advance.md").read_text(errors="replace"), "advance") if (d / "advance.md").is_file() else None
            w = (d / "winner.md").read_text().split(":")[0] if (d / "winner.md").is_file() else ""
            if not isinstance(a, dict) or not str(a.get("verdict", "")).startswith("new"):
                return f"{d}/advance.md does not say the winner is new: `idea_advance {d.name} <reading.md>` comes before its prereg"
            return "" if re.search(rf"^\W*Method:\s*selected\s+{re.escape(d.as_posix())}\s+{w}\b", text, re.M) else (
                f"the prereg tests the winner: 'Method: selected {d.as_posix()} {w}'")
        if (d / "trial.md").read_text() not in text:
            return f"the brief does not hold {d}/trial.md unchanged: write it with `idea.py brief {d.name} {f}`"
        if not retry:
            twin = [b for b in Path("experiments").glob("*/calls/exec_p*.PROMPT.md") if b.resolve() != f.resolve() and
                    f"Basis: selection {d.as_posix()}\n" in b.read_text(errors="replace")]
            if twin:
                return f"{twin[0]} already runs this selection; a repeat of a failed run is `Basis: retry {twin[0].name}`"
        return ""
    pid = re.match(r"`?([\w.-]+)`?[\s/]+(S\d+)", step)
    if pid and plan.meta(plan.PLANS / pid.group(1)).get("made", t0) < t0:
        return ""                                              # a plan from before the idea cycle keeps its steps
    if retry:
        o = f.parent / Path(retry.group(1)).name
        if not o.is_file() or o.resolve() == f.resolve():
            return f"it repeats no brief here: {retry.group(1)}"
        if "Basis: selection " in o.read_text(errors="replace"):
            return f"the run it repeats came from a selection: keep that brief's fixed text ({o.name})"
        if o.stat().st_mtime < t0:
            return ""
    if re.match(r"user\b", step):                               # the user asked for this run in their own words
        q = re.search(r"[\"“'](.{4,})[\"”']", step)
        return "" if q and plan.said(q.group(1)) else "no message of the user holds the words of 'Plan step: user': quote them exactly"
    m = re.search(r"^\W*Method:\s*unchanged\b\W*(.*)$", text, re.M)
    if not m or len(m.group(1)) < 15 or ";" not in m.group(1):
        return METHOD
    if re.search(r"^\W*Contribution:\s*new\b", text, re.M):
        return "'Contribution: new' is a method of ours, not 'Method: unchanged': it starts from an idea cycle (PROCESS.md 'Step 1: Idea cycle')"
    if pid and plan.step_of(f)[1] == "idea":
        return "an idea step runs only its selection's trial"
    return ""


def show() -> int:
    for d in sorted(IDEAS.glob("*/")):
        if (d / "angles.json").is_file():
            t = json.loads((d / "angles.json").read_text())
            print(f"IDEA {d.name}: turn {t['turn'] + 1}: " + ", ".join(f"{m} {'+'.join(a)}" for m, a in t["angles"].items()))
        if not (d / "select.md").is_file():
            print(f"IDEA {d.name}: no selection yet: " + ((d / "cycle.done").read_text().strip() if (d / "cycle.done").is_file() else "running or stopped"))
            continue
        why, runs = verify(d), trial_runs(d)
        out = why or f"selected by {selected_by(d)}: " + (", ".join(selection(d)["chosen"]) or "none")
        if not why:
            out += "; trial " + ", ".join(f"{b.parent.parent.name}/{b.name.split('.')[0]}" for b, _ in runs) if runs else "; TRIAL NOT STARTED"
            if any(r.is_file() for _, r in runs) and not d.name.endswith("-2") and not (d / "winner.md").is_file() and not (IDEAS / f"{d.name}-2").exists():
                out += f"; its result is here: read it, then idea_advance (a winner) or idea_again {d.name} (none)"
        print(f"IDEA {d.name}: {out}")
    return 0


def main(a) -> int:
    if a[:1] == ["check"] and not Path("kit.json").is_file() and not IDEAS.is_dir():
        return 0                                               # no project settings, no idea cycle
    if not Path("CHARTER.md").is_file():
        die("run it from the project root (no CHARTER.md here)")
    c, r = (a[0] if a else ""), a[1:]
    if c == "check" and len(r) == 1:
        why = check(Path(r[0]))
        return print(why, file=sys.stderr) or 1 if why else 0
    if c == "valid" and len(r) == 1:
        selection(cycle(r[0]))
        return 0
    if c == "selector" and len(r) in (1, 3, 5):
        o = dict(zip(r[1::2], r[2::2]))
        return selector(r[0], o.get("--used", ""), o.get("--skipped", ""))
    if c == "remedies" and len(r) == 2:
        remedies(cycle(r[0]) / f"{r[1]}.md")
        return 0
    try:
        return {"new": lambda: new(*r), "refresh": lambda: refresh(*r), "again": lambda: again(*r), "pack": lambda: pack(*r), "trial": lambda: trial(*r),
                "brief": lambda: brief(r[0], r[1], r[2] if len(r) > 2 else None), "show": show}[c]()
    except (KeyError, IndexError, TypeError):
        sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
