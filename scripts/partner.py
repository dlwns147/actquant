#!/usr/bin/env python3
"""The partner of an investigation (user 12-22): Codex astra reads what the researcher relies on, by itself, from the first run to
the close (the line of work is decided with two other models before it: `lab.py decide`); it replaces the step review, the reading beside the researcher and the finding check on every investigation (12-23: also those that
were under way before it: they join at their next run or hourly check, `p0`, with one turn at once when a run of theirs is open, and are read from there on; the backlog and closed ones are not).
Nothing is queued: what is new is read from the investigation's own records (jobs.jsonl, results.jsonl, the closing row) past the point
the last answer reached (partner/pN.json), so a crash loses nothing. One worker per investigation (a lock); lab.py starts it at a run,
a run's end, a result and a close, and the hourly check starts it again when something is still unread.

A turn is a new call every time (12-22: a resumed thread cost more at each turn and lives on one machine). When:
  close   at once: afresh, without the earlier answers; the conclusion is provisional and its evidence kept until it is settled
  follow  changed code, ended GPU runs and results together, at most one turn an hour; at once for the first code and
          for changed code that reserves BIG GPU-h or more
Where the user asked for it (12-31), kit.json {"partner": {"models": ["codex", "gemini"]}} lets Gemini Neon read too, apart from Codex: the close, and a turn SPAN after its own last reading of that
investigation, where a choice rests on what is new (the first results after a decision, new code that reserves BIG GPU-h), on all that is new since then, while the week's quota leaves enough for the decisions and reviews
(01-01: by the clock alone, every 2 h, it took half of all Gemini use; of 22 such turns 4 changed much, none because of the time passed). Its answer is partner/pN.gemini.md, told in the same line. The turn stays Codex's: without Codex's answer it is asked again (Gemini's is kept for it), without Gemini's it stands.
"""
from __future__ import annotations

import difflib
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import lab

WAIT = 900                                          # s from the start of a turn that Gemini's answer is waited for (Codex's takes about 3 min)
FLOOR, PACE = 20, 13                                # % of Gemini's week left under which it reads no turn: FLOOR, and PACE for each day to the week's end (what decisions, reviews and checks use a day, 01-01)
OFF = bool(os.environ.get("KIT_NO_PARTNER"))       # tests: never a real model
GAP, BIG, TRIES, AGAIN, SPAN = 3600, 4.0, 2, 3000, 21600       # AGAIN: a failed follow or close is asked again after 50 min, whatever arrives meanwhile


def turns(d: Path) -> list:
    """The finished turns, oldest first: {n, kind, t, jobs, results, revs, tell, failed?, answered?}."""
    out = []
    for f in (d / "partner").glob("p*.json"):
        try:
            out.append({**json.loads(f.read_text()), "n": f.stem})
        except (OSError, ValueError):
            pass
    return sorted(out, key=lambda x: int(x["n"][1:]))


def begun(ts: list) -> bool:
    return any(t["kind"] in ("plan", "join") for t in ts)


def ran(d: Path) -> bool:
    return any(lab.gpus(r) for r in lab.runs(d).values())


def meet(d: Path) -> None:
    """Joins an open investigation that already measured before the partner followed it; called before a new row is written, never after."""
    if not OFF and not turns(d) and (d / "log.md").is_file() and ran(d) and d.name not in lab.closed_exps():
        join(d)


def begin(d: Path) -> None:
    """The partner follows from here on: called at a GPU run that may start, before its row is written, so its code is new."""
    if not OFF and not turns(d) and d.name not in lab.closed_exps():
        join(d)


def join(d: Path) -> None:
    """First contact with an investigation that was under way without the partner (p0, no call): what is on record now is the baseline, what
    comes after it is read (12-23: opening dates chose the second reader, and the two longest investigations stayed on the old one). One
    with a GPU run open (`live`) gets its first turn at once, on what those runs rest on."""
    u = unread(d)
    live = [i for i, x in lab.runs(d).items() if lab.gpus(x) and lab.run_state(x)[0] == "live"]
    (d / "partner").mkdir(exist_ok=True)
    tmp = d / "partner" / f"join.{os.getpid()}"
    tmp.write_text(json.dumps({"kind": "join", "jobs": u["jobs"], "results": u["at"], "revs": u["revs"], "live": live, **({} if ran(d) else {"new": True}), "t": time.time(), "tell": False}) + "\n")
    try:
        os.link(tmp, d / "partner" / "p0.json")               # whole and once: two processes never move the baseline
    except FileExistsError:
        pass
    tmp.unlink()


def tail(f: Path, at: int) -> tuple:
    """(rows after byte `at`, the byte the last whole line ends at)."""
    try:
        with f.open("rb") as h:
            h.seek(at)
            b = h.read()
    except OSError:
        return [], at
    b = b[:b.rfind(b"\n") + 1]
    rows = []
    for ln in b.decode(errors="replace").splitlines():
        try:
            rows.append(json.loads(ln))
        except ValueError:
            pass
    return rows, at + len(b)


def rows(t: str) -> list:
    """The questions of a plan's `## Open decisions` lines that are still open and not put off, in their order; a remark in brackets is no part of a question."""
    m, out = re.search(r"^## Open decisions[^\n]*\n(.*?)(?=^## |\Z)", t, re.S | re.M), []
    for ln in m.group(1).splitlines() if m else []:
        c = [x.strip() for x in ln[2:].split("|")] if re.match(r"[-*] ", ln) else [x.strip() for x in ln.strip().strip("|").split("|")] if ln.startswith("|") else []       # a list, or a table
        if ln.startswith("|") and (all(re.fullmatch(r":?-+:?", x) for x in c) or re.match(r"(?:open )?(?:question|decision)s?$", c[0], re.I)):
            continue
        if c and not any(re.match(r"\W*(?:STANDING )?(?:RULE|SETTLED|DEAD|DROPPED|CLOSED|STOPPED|PUT OFF|DEFERRED|LATER)\b", x, re.I) for x in c[:2]):
            out += [q for q in [re.sub(r"\s*\([^()]*\)", "", c[0]).strip()] if q]
    return out


def plan_lines(t: str) -> tuple:
    """The entries of a plan's `## Open decisions`, each whole with the lines that go on under it: (those that stand, those settled, dropped, closed or dead)."""
    m, out = re.search(r"^## Open decisions[^\n]*\n(.*?)(?=^## |^# |\Z)", t, re.S | re.M), []
    for ln in m.group(1).splitlines() if m else []:
        if ln.startswith("|") and (not ln.strip("|-: ") or re.match(r"\|\s*(?:open )?(?:question|decision)s?\s*\|", ln, re.I)):
            continue
        if re.match(r"[-*] |\|", ln) or ln.strip() and not out:
            out.append(ln)
        elif ln.strip():
            out[-1] += "\n" + ln
    word = r"\W*(?:SETTLED|DEAD|DROPPED|CLOSED)(?![\w-])"
    def over(e):
        """Said by the answer's first word, or before the question in brackets, capitals or with a date ("Closed form?" is a question); one that leaves a part open stands."""
        c = [x.strip() for x in e.lstrip("-* |").split("|")]
        q, a = c[0], c[1] if len(c) > 1 else ""
        said = a if re.match(word, a, re.I) else q if re.match(word, q) or re.match(rf"[(\[]{word}", q, re.I) or re.match(rf"{word} \d", q, re.I) else ""
        return bool(said) and not re.search(r"\bopen\b", re.split(r"[.;:]\s", said)[0], re.I)
    return [e for e in out if not over(e)], [e for e in out if over(e)]


def decision(x: dict) -> str:
    """A row of decided.jsonl whole: what was asked, what was chosen, what follows which outcome."""
    return f"{(x.get('covers') or ['?'])[0]} -> {x.get('take')}" + "".join(f" | after: {c}" for c in x.get("then") or [])


def same(a: str, b: str) -> bool:
    """The same question in other words; another number, size or version (runs and investigations apart) is another question."""
    size = lambda t: {x for x in re.findall(r"[\w.-]*\d[\w.-]*", t.lower().replace("e-0", "e-")) if not re.fullmatch(r"(e-\d+-?)?r?\d*[.-]?|e-\d+.*", x) or x.isdigit()}
    m = difflib.SequenceMatcher(None, a.lower(), b.lower())
    return a == b or size(a) == size(b) and m.real_quick_ratio() >= .6 and m.quick_ratio() >= .6 and m.ratio() >= .6


def course(d: Path) -> dict:
    """What the investigation asks now: its Question line, and the open questions of the plan."""
    read = lambda f: (d / f).read_text(errors="replace") if (d / f).is_file() else ""
    m = re.search(r"^- Question: (.*)", read("log.md"), re.M)
    return {"question": m.group(1).strip() if m else "", "open": rows(read("plan.md"))}


def unread(d: Path, last: dict | None = None) -> dict:
    """What no answer has read yet (or what is new since the turn `last`): new code that a GPU run uses, ended GPU runs, results; and the byte offsets it reaches."""
    last = (turns(d) or [{}])[-1] if last is None else last
    jobs, ja = tail(d / "jobs.jsonl", last.get("jobs", 0))
    res, ra = tail(d / "results.jsonl", last.get("results", 0))
    all_, revs, code, ended = lab.runs(d), list(last.get("revs", [])), [], []
    for x in jobs:
        r = all_.get(x.get("run_id"), {})
        if not lab.gpus(r):
            continue
        if x.get("code_rev") and x["code_rev"] not in revs:
            revs.append(x["code_rev"])
            code.append((x["run_id"], lab.gpus(r) * float(r.get("hours") or 0)))
        if x.get("event") == "end" and x.get("status") != "cancelled":      # withdrawn while queued: nothing to read
            ended.append(x["run_id"])
    return {"code": code, "ended": ended, "results": res, "jobs": ja, "at": ra, "revs": revs}


def settled(d: Path) -> str:
    """Of a closed investigation: '' settled (or closed before the partner followed it), 'running' (its closing turn has not answered yet), else the turn that differs."""
    ts = turns(d)
    c = [t for t in ts if t["kind"] == "close"]
    return "" if OFF or not ts else "running" if not c else "" if c[-1].get("answered") or not c[-1]["tell"] else c[-1]["n"]


def due(d: Path) -> tuple:
    """(kind, seconds to wait) of the next turn; ('', 0) when there is none."""
    k, w = _due(d)
    try:
        f = json.loads((d / "partner" / "failed").read_text())
    except (OSError, ValueError):
        f = {}
    return k, max(w, f["t"] + AGAIN - time.time()) if f and f.get("kind") == k else w


def _due(d: Path) -> tuple:
    ts = turns(d)
    if d.name in lab.closed_exps():
        return ("close", 0) if settled(d) == "running" else ("", 0)
    if not begun(ts):
        return "", 0
    if ts[-1].get("live"):                                    # joined with runs open, no turn yet
        return "follow", 0
    u = unread(d)
    if not (u["code"] or u["ended"] or u["results"]):
        return "", 0
    f = [t for t in ts if t["kind"] == "follow"]
    if weighty(ts, u["code"]):
        return "follow", 0
    return "follow", max(0, (f[-1]["t"] if f else ts[-1]["t"]) + GAP - time.time())


def elsewhere(d: Path, since: float) -> list:
    """Results other investigations logged since this one's last answer: a reason written here may be settled there."""
    at = time.strftime("%Y-%m-%d %H:%M", time.localtime(since))
    out = [(str(x.get("t")), f.parent.name, x) for f in d.parent.glob("E-*/results.jsonl") if f.parent != d for x in lab.jsonl(f)
           if str(x.get("t") or "") >= at]
    return [f"- {t} {e} {x.get('run') or ''}: {x.get('result')}" for t, e, x in sorted(out, key=lambda y: y[:2])]


def replanned(d: Path, n: str, ts: list, seat: str = "") -> str:
    """The plan this turn reads: partner/<n>.plan, a copy (the file may change meanwhile), beside what changed since the plan an answer last had
    (12-26: a new step was read only once its code ran or its result was in). The answer's row names its copy, so a failed or killed turn moves nothing."""
    if not (d / "plan.md").is_file():
        return ""
    p = d / "partner"
    t = (p / f"{n}.plan" if seat and (p / f"{n}.plan").is_file() else d / "plan.md").read_text(errors="replace")
    was = next((p / x["plan"] for x in reversed(ts) if x.get("plan") and (p / x["plan"]).is_file()), None)
    b = was.read_text(errors="replace") if was else ""
    if was and b == t:
        return ""
    (p / f"{n}.plan").write_text(t)
    if not was:
        return f"The plan as it stands: experiments/{d.name}/partner/{n}.plan (a copy of plan.md; its open steps matter)."
    (p / f"{n}{seat}.plan.diff").write_text("".join(ln if ln.endswith("\n") else ln + "\n" for ln in difflib.unified_diff(b.splitlines(True), t.splitlines(True), was.name, f"{n}.plan")))
    return (f"The plan changed since an answer last read it: experiments/{d.name}/partner/{n}{seat}.plan.diff (whole: {n}.plan). For each new or changed step: "
            "which earlier result already answers it or changes how it will be read?")


def weighty(ts: list, code: list) -> bool:
    """The first code of an investigation, or changed code that reserves BIG GPU-h or more."""
    return bool(code) and (not any(t["kind"] == "follow" for t in ts) or max(h for _, h in code) >= BIG)


def theirs(d: Path, ts: list) -> list:
    """The turns up to Gemini's last reading (all of them before its first)."""
    k = [i for i, t in enumerate(ts) if (d / "partner" / f"{t['n']}.gemini.md").is_file()]
    return ts[:k[-1]] + [{**ts[k[-1]], **ts[k[-1]].get("gemini", {})}] if k else ts


def rests(d: Path, u: dict, since: float) -> bool:
    """A choice rests on what is new: results have come after a decision made since `since`, or new code reserves BIG GPU-h."""
    if any(h >= BIG for _, h in u["code"]):
        return True
    at = max([str(x.get("t") or "") for x in lab.jsonl(d / "decided.jsonl")] or [""])
    return at >= time.strftime("%Y-%m-%d %H:%M", time.localtime(since)) and any(str(x.get("t") or "") >= at for x in lab.jsonl(d / "results.jsonl"))


def second(d: Path, kind: str, ts: list, u: dict) -> bool:
    """Gemini reads this turn too: asked for in kit.json, the close or SPAN after its last reading here where a choice rests on what is new, and it can (on, installed, quota)."""
    mine = theirs(d, ts)
    last = mine[-1]["t"] if mine and (d / "partner" / f"{mine[-1]['n']}.gemini.md").is_file() else 0
    if kind != "close" and (time.time() - last < SPAN or not rests(d, u, last)):
        return False
    try:
        m = json.loads(Path("kit.json").read_text())["partner"]["models"]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return "gemini" in m and not lab.gemini_off("partner", FLOOR, PACE)


def ask(d: Path, kind: str, u: dict, ts: list, n: str = "p", seat: str = "") -> str:
    """The turn's prompt: the principle, the partner's question, and what is new (paths and ids, never the researcher's reading). `seat`: '.gemini' for the
    second reader, whose earlier answers are its own."""
    e, runs, was = d.name, lab.runs(d), ts
    if seat and kind == "follow" and len(mine := theirs(d, ts)) < len(ts):      # what is new to this reader
        was, u = mine, unread(d, mine[-1])
    p = "".join((lab.KIT / "prompts" / f).read_text() + "\n" for f in ("review_principle.md", "lab_partner.md"))
    out = [p.replace("@ROOT@", str(Path.cwd().resolve())).replace("@EXP@", str(d.resolve())), f"# This turn ({lab.now()})"]
    if kind == "follow" and (x := replanned(d, n, was, seat)):
        out.append(x)
    if u["code"]:
        kept = lambda r: (f"code_at {runs[r]['code_at'][:12]}" if runs[r].get("code_at") else "its code.tgz" if (d / "runs" / r.rsplit("-", 1)[1] / "code.tgz").is_file()
                          else "its code was not kept: read code/ as it is now, and say so")
        out.append("New or changed code behind a GPU run: " + ", ".join(f"{r} ({h:g} GPU-h, {kept(r)})" for r, h in u["code"])
                   + ("" if not any(runs[r].get("code_at") for r, _ in u["code"]) else f". Read what ran at its code_at: `git show <code_at>:./experiments/{e}/code/<file>`; what changed since an earlier run: `git diff <its code_at> <code_at> -- ./experiments/{e}/code` "
                     "(the same for another investigation's code/ that the command calls)."))
    if u["ended"]:
        out.append("Ended runs, read their raw outputs first:\n" + "\n".join(f"- {r} {runs[r].get('status')}{'' if kind == 'close' else ': ' + (runs[r].get('note') or '')} | log {runs[r].get('log')}" for r in dict.fromkeys(u["ended"])))
    if u["results"]:
        out.append(f"{len(u['results'])} new result line(s) at the end of experiments/{e}/results.jsonl (the researcher's reading: open it after your own).")
    if kind == "close":
        (d / "partner" / "closing.txt").write_text(lab.learned(e) + "\n")
        q = re.search(r"^- Question: (.*)", (d / "log.md").read_text(errors="replace"), re.M)
        out.append(f"The investigation is closed. Answer its question from the raw records: {q.group(1) if q else '?'}\nBefore opening log.md, results.jsonl, knowledge/outcomes.jsonl or anything under partner/, state in "
                   f"one message the strongest conclusion the records support and its limits. Then open experiments/{e}/partner/closing.txt (the researcher's sentence; no other file there) and "
                   "compare. Last line `tell: yes` if that sentence claims more, less or something different than the records support, else `tell: no`. Give the supported sentence and the decisive evidence.")
    elif ts:
        mine = [t for t in ts if t["kind"] != "join" and (d / "partner" / f"{t['n']}{seat}.md").is_file()]
        out.append("Your earlier answers (open them after your own reading): " + ", ".join(f"experiments/{e}/partner/{t['n']}{seat}.md" for t in mine) if mine else
                   "Your first turn on this investigation, which another model has followed so far: start with its plan and what the runs below rest on. Is each compared method what it is said to be (its code and settings against its source), and can this comparison answer the question?" if len(ts) > 1 else
                   "Your first turn on this investigation: start with its plan, then the code of its first runs. Is each compared method what it is said to be (its code and settings against its source), and can this comparison answer the question?" if ts[-1].get("new") else
                   f"Your first turn on an investigation already under way: earlier runs are not listed. Open when you joined: {', '.join(ts[-1].get('live') or []) or 'none'}. Start with what the open and new "
                   "runs rest on, whatever its age, and the last day's results: is each compared method what it is said to be (its code and settings against its source), and can this comparison answer the question?")
        if row := (lab.jsonl(d / "decided.jsonl") or [None])[-1]:
            out.append(f"What the work does now was decided before it began (experiments/{e}/decided.jsonl, last row{'; their answers: experiments/' + e + '/ideas/' + row['round'] + '/' if row.get('round') else '; the user chose it' if row.get('user') else '; it was under way before that'}). Judge the runs against it. Only when the work has left that line (what runs or is planned next pursues another cause or another method than it names, or a result has ended it and the work goes on) write the line `course: <which, in one plain sentence>` just before your last line: two other models then look at where the investigation goes. The cutoff, design or reading of a single test is no such thing, it belongs in your answer; most turns have none.")
        if o := lab.owed(d):
            out.append("Taken from earlier answers and reviews and not done yet:\n" + "\n".join(o) + "\nSay it when what now runs, or a result, rests on one of them.")
        new = elsewhere(d, was[-1]["t"])
        if new:
            out.append("Results of other investigations since then:\n" + "\n".join(new))
    if seat:
        out.append(f"Another model answers this same turn apart from you: open no {n}.md, {n}.part or {n}.log under experiments/{e}/partner/, and its older answers there only after your own reading. "
                   f"Paths are relative to {Path.cwd().resolve()}. Every number you report names its file and line.")
    return "\n\n".join(out) + "\n"


def gemini(a: Path, text: str, name: str) -> subprocess.Popen:
    """Starts the second reader on a turn; its answer comes to `a`, in the only folder the call can write in."""
    g = a.parent.resolve()
    g.mkdir(parents=True, exist_ok=True)
    (g / "PROMPT.md").write_text(text)
    with (g / "call.log").open("w") as lf:
        q = subprocess.Popen(["bash", "-c", 'source "$1/kit.sh"; gm "$2" "$2/answer.md" "$2/answer.json" partner', "x", str(Path(__file__).resolve().parent), str(g)],
                             stdin=subprocess.DEVNULL, stdout=lf, stderr=lf, start_new_session=True, env={**os.environ, "CL_ROOT": str(Path.cwd().resolve())})
    with Path("process/calls_running.txt").open("a") as c:
        c.write(f"{q.pid} lab-partner-{name}-gemini {a}\n")
    return q


def said(t: str) -> list:
    """The `tell:` answers of a text: at a close whether the sentence differs (yes / no), else whether the researcher must be woken for it (now / later)."""
    return [x.lower() in ("yes", "now") for x in re.findall(r"^\W*tell:\W*(yes|no|now|later)\b", t, re.M | re.I)]


def wait(q: subprocess.Popen, s: float) -> None:
    """Until the call ends, at most s seconds; then it is ended."""
    for sig, t in ((15, max(1, s)), (9, 20)):
        try:
            q.wait(t)
            return
        except subprocess.TimeoutExpired:
            os.killpg(q.pid, sig)
    q.wait()


def turn(d: Path, kind: str) -> bool:
    ts, u = turns(d), unread(d)
    n = f"p{1 + max([int(t['n'][1:]) for t in ts] or [0])}"
    p = d / "partner"
    out, tmp = p / f"{n}.md", p / f"{n}.part"
    row = {"kind": kind, "jobs": u["jobs"], "results": u["at"], "revs": u["revs"]}   # what this call was given, not what is there when it ends
    two = second(d, kind, ts, u)
    a, t0, t = p / "gemini" / f"{n}-{kind}" / "answer.md", time.time(), ""
    (p / f"{n}.prompt").write_text(ask(d, kind, u, ts, n) + (f"\nAnother model answers this same turn apart from you: open nothing under experiments/{d.name}/partner/gemini/.\n" if two or a.is_file() else ""))
    cmd = ["codex", "exec", "-c", "web_search=\"live\"", "-m", "gpt-6.3-astra", "-c", "model_reasoning_effort=medium", "--sandbox", "read-only", "--skip-git-repo-check", "--json",
           "--output-last-message", str(tmp.resolve()), "-"]
    if os.environ.get("LAB_CHECK_CMD"):                       # tests: never a real model
        cmd = ["bash", "-c", os.environ["LAB_CHECK_CMD"], "x", str(tmp.resolve())]
    if two and not a.is_file():                               # what Gemini was given: its answer may outlive this try (Codex's fails, more arrives, the turn is asked again)
        a.parent.mkdir(parents=True, exist_ok=True)
        if (d / "plan.md").is_file():
            (p / f"{n}.gemini.plan").write_text((d / "plan.md").read_text(errors="replace"))
        (a.parent / "given.json").write_text(json.dumps({"jobs": u["jobs"], "results": u["at"], "revs": u["revs"], "t": t0, **({"plan": f"{n}.gemini.plan"} if (d / "plan.md").is_file() else {})}) + "\n")
    g = None if a.is_file() or not two else gemini(a, ask(d, kind, u, ts, n, ".gemini"), f"{d.name}-{n}")     # there already: this turn's, kept when Codex gave none
    for _ in range(TRIES):
        tmp.unlink(missing_ok=True)
        with (p / f"{n}.prompt").open() as i, (p / f"{n}.log").open("w") as lf:
            q = subprocess.Popen(cmd, stdin=i, stdout=lf, stderr=lf, start_new_session=True)
            with Path("process/calls_running.txt").open("a") as c:
                c.write(f"{q.pid} lab-partner-{d.name}-{n} {out}\n")
            wait(q, 1500)
        t = tmp.read_text(errors="replace") if tmp.is_file() else ""
        if said(t):
            break
        t = ""
    if g:
        wait(g, WAIT - (time.time() - t0))
        for x in (*a.parent.glob("*.stream"), a.parent / "PROMPT.md"):       # its receipt stays (tokens); the megabytes of file reads do not go into git
            x.unlink(missing_ok=True)
    two = a.read_text(errors="replace") if a.is_file() else ""
    if not said(two):
        a.unlink(missing_ok=True)
        two = ""
    at = time.strftime("%m-%d %H:%M")
    if not t:
        (p / "failed").write_text(json.dumps({"kind": kind, "t": time.time()}))
        return False                                          # still unread: asked again after AGAIN
    (p / "failed").unlink(missing_ok=True)
    os.replace(tmp, out)
    if two:
        os.replace(a, p / f"{n}.gemini.md")
        row["gemini"] = json.loads(g_.read_text()) if (g_ := a.parent / "given.json").is_file() else {}
    yes = [f"{n}{x}.md" for x, y in (("", t), (".gemini", two)) if y and said(y)[-1]]     # of a close: those that differ; else those that cannot wait
    tell, every = bool(yes), yes if kind == "close" else [f"{n}{x}.md" for x, y in (("", t), (".gemini", two)) if y]
    if kind != "close" and (p / f"{n}.plan").is_file():
        row["plan"] = f"{n}.plan"                             # what the next turn's plan is compared with
    lg = p / f"{n}.log"                                       # its own messages and its tokens stay (megabytes of file reads do not go into git)
    lg.write_text("".join(ln + "\n" for ln in lg.read_text(errors="replace").splitlines() if '"agent_message"' in ln or '"turn.completed"' in ln))
    e, f, ks = d.name, " and ".join(f"experiments/{d.name}/partner/{x}" for x in every), []
    for x in (t, two or "") if kind != "close" else ():
        if (m := re.findall(r"^\W*method:\s*(\S.*)", x, re.M | re.I)) and lab.said_method(m[-1]) not in ("", "none"):
            if k := lab.compare(e, lab.said_method(m[-1])):       # one that is built and no comparison covers: its next run waits for it
                ks.append(k)
                lab.log(e, f"the partner ({n}) found a method no comparison covers; prior/{k} compares it: {lab.said_method(m[-1])}")
    off = next((z for x in (t, two or "") if kind != "close" for z in re.findall(r"^\W*course:\s*(\S.*)", x, re.M | re.I) if z.strip("`*. ").lower() not in ("", "none", "no")), "")
    if off:
        (d / "partner" / "course").write_text(off + "\n")       # kept until a round starts: too soon after the last, the hourly check takes it up
    if off and (why := lab.course_due(d)):
        lab.ask_all(e, why)
    named = "".join(f"; it found a method of yours that no comparison covers, and that is being compared now, prior/{k}: where you decide on the same one, `--method {k}`, no second comparison in your words" for k in ks)
    if kind == "close" and tell:
        lab.news(act(e, n, yes))
    elif kind != "close":                                     # every answer; one that can wait is held for an idle session by the status hook, which knows it by these words
        lab.news(f"ENDED {at} partner {e} {n}{': it cannot wait' if tell else ' (can wait)'}: read {f} whole, decide, and write in the notebook what you take or not and why; what you take and do not do at once: `lab.py owe {e} \"<what, and before what>\" --from {n}`{named}")
    # recorded after it is told: a worker killed between the two tells twice, never leaves the researcher waiting
    (p / f"{n}.json").write_text(json.dumps({**row, "t": time.time(), "tell": tell, "yes": yes}) + "\n")
    if kind == "close" and not tell:
        lab.release(d, e)
        lab.log(e, f"close settled: the partner rebuilt the conclusion from the records ({n})")
    return True


def act(e: str, n: str, yes: list | None = None) -> str:
    if yes is None:
        yes = next((t.get("yes") for t in turns(Path("experiments") / e) if t["n"] == n), None)
    return (f"CHECK {e} {n} differs from the closing sentence: read {' and '.join(f'experiments/{e}/partner/{x}' for x in yes or [n + '.md'])} whole, then `lab.py close {e} \"<the sentence, corrected, "
            f"or kept with why>\"` once more")


def code() -> list:
    return [f.stat().st_mtime_ns for f in (Path(__file__).resolve(), Path(lab.__file__).resolve())]


def work(e: str) -> int:
    d, born = lab.exp(e), code()
    (d / "partner").mkdir(exist_ok=True)
    while due(d)[0]:
        with (d / "partner" / "lock").open("a") as lk:
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return 0                                      # the worker there reads the records again before it ends
            while (k := due(d))[0]:
                if k[1] > 0:
                    time.sleep(min(20, k[1]))                 # looks again: a close or a large run does not wait for the hour
                elif born != code():                          # the kit was updated while it waited: an old worker read new prompts (12-26)
                    os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve()), e])
                elif not turn(d, k[0]):
                    return 1
    return 0


def wake(e: str) -> None:
    d = Path("experiments") / e
    if OFF:
        return
    meet(d)
    if due(d)[0]:
        (d / "partner").mkdir(exist_ok=True)
        with (d / "partner" / "worker.log").open("a") as lf:
            subprocess.Popen([sys.executable, str(Path(__file__).resolve()), e], stdin=subprocess.DEVNULL, stdout=lf, stderr=lf, start_new_session=True)


if __name__ == "__main__":
    try:                                                      # started again by cron too: its call stays inside the login node's shared limit (01-02)
        subprocess.run(["bash", str(Path(__file__).resolve().parent / "login_cap.sh"), str(os.getpid())], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        pass
    sys.exit(work(sys.argv[1]))
