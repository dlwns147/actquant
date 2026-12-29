#!/usr/bin/env python3
"""The partner of an investigation (user 12-22): Codex astra reads what the researcher is about to rely on, by itself, from the plan to
the close; it replaces the step review, the reading beside the researcher and the finding check on every investigation (12-23: also those that
were under way before it: they join at their next run or hourly check, `p0`, with one turn at once when a run of theirs is open, and are read from there on; the backlog and closed ones are not).
Nothing is queued: what is new is read from the investigation's own records (jobs.jsonl, results.jsonl, the closing row) past the point
the last answer reached (partner/pN.json), so a crash loses nothing. One worker per investigation (a lock); lab.py starts it at a run,
a run's end, a result and a close, and the hourly check starts it again when something is still unread.

A turn is a new call every time (12-22: a resumed thread cost more at each turn and lives on one machine). When:
  plan    the course, by three models apart (user 12-29: Codex, Claude Opus, Gemini or Fable; prompts/lab_course.md: the user's words and the results before the plan), in one
          answer file: before the first GPU run of an investigation that has none yet (the one turn the researcher waits for), and when its question changes: the first open line of
          `## Open decisions` is one no such turn has seen, or the Question line is another (`moved`; nothing waits, COURSE s apart at least). 12-30: until then a budget
          raise asked for it, and an investigation with 1,200 GPU-h changed its question 23 times in two days without one
  close   at once: afresh, without the earlier answers; the conclusion is provisional and its evidence kept until it is settled
  follow  changed code, ended GPU runs and results together, at most one turn an hour; at once for the first code after the plan and
          for changed code that reserves BIG GPU-h or more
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

OFF = bool(os.environ.get("KIT_NO_PARTNER"))       # tests: never a real model
GAP, BIG, TRIES, AGAIN, COURSE, MOVED_SINCE = 3600, 4.0, 2, 3000, 10800, 1798584000       # AGAIN: a failed follow or close is asked again after 50 min, whatever arrives meanwhile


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


def join(d: Path) -> None:
    """First contact with an investigation that was under way without the partner (p0, no call): what is on record now is the baseline, what
    comes after it is read (12-23: opening dates chose the second reader, and the two longest investigations stayed on the old one). One
    with a GPU run open (`live`) gets its first turn at once, on what those runs rest on."""
    u = unread(d)
    live = [i for i, x in lab.runs(d).items() if lab.gpus(x) and lab.run_state(x)[0] == "live"]
    (d / "partner").mkdir(exist_ok=True)
    tmp = d / "partner" / f"join.{os.getpid()}"
    tmp.write_text(json.dumps({"kind": "join", "jobs": u["jobs"], "results": u["at"], "revs": u["revs"], "live": live, "t": time.time(), "tell": False}) + "\n")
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
    """The questions of a plan's `## Open decisions` lines that are still open, in their order; a remark in brackets is no part of a question."""
    m, out = re.search(r"^## Open decisions[^\n]*\n(.*?)(?=^## |\Z)", t, re.S | re.M), []
    for ln in m.group(1).splitlines() if m else []:
        c = [x.strip() for x in ln[2:].split("|")] if ln.startswith("- ") else []
        if c and not any(re.match(r"\W*(?:STANDING )?(?:RULE|SETTLED|DEAD|DROPPED|CLOSED)\b", x, re.I) for x in c[:2]):
            out += [q for q in [re.sub(r"\s*\([^()]*\)", "", c[0]).strip()] if q]
    return out


def same(a: str, b: str) -> bool:
    m = difflib.SequenceMatcher(None, a.lower(), b.lower())
    return a == b or m.real_quick_ratio() >= .6 and m.quick_ratio() >= .6 and m.ratio() >= .6


def course(d: Path) -> dict:
    """What the investigation asks now, as a course turn records it: its Question line, and the open questions of the plan."""
    read = lambda f: (d / f).read_text(errors="replace") if (d / f).is_file() else ""
    m = re.search(r"^- Question: (.*)", read("log.md"), re.M)
    return {"question": m.group(1).strip() if m else "", "open": rows(read("plan.md"))}


def moved(d: Path, ts: list) -> str:
    """The question the work turned to since three models last judged its course, '' when there is none. A question that stood in a plan one of them
    read, first or not, was judged (a new order alone asks nobody); so was everything an answer read before MOVED_SINCE (12-30: not retroactive)."""
    if (d / "plan.md").is_file() and (d / "plan.md").stat().st_mtime < MOVED_SINCE:
        return ""
    now, seen, last = course(d), [], ""
    for t in ts:
        if t["kind"] == "plan" and "open" in t:
            seen += t["open"]
            last = t.get("question") or last
        elif t["t"] < MOVED_SINCE and t.get("plan") and (d / "partner" / t["plan"]).is_file():
            seen += rows((d / "partner" / t["plan"]).read_text(errors="replace"))
    if last and now["question"] and now["question"] != last:
        return now["question"]
    return next((q for q in now["open"][:1] if not any(same(q, s) for s in dict.fromkeys(seen))), "")


def unread(d: Path) -> dict:
    """What no answer has read yet: new code that a GPU run uses, ended GPU runs, results; and the byte offsets it reaches."""
    last = (turns(d) or [{}])[-1]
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
        return ("plan", 0) if (d / "partner" / "asked").is_file() else ("", 0)
    if ts[-1].get("live"):                                    # joined with runs open, no turn yet
        return "follow", 0
    try:
        f = json.loads((d / "partner" / "failed").read_text())
    except (OSError, ValueError):
        f = {}
    if time.time() - max([t["t"] for t in ts if t["kind"] == "plan"] + [f.get("t", 0) if f.get("kind") == "plan" else 0]) >= COURSE and moved(d, ts):
        return "plan", 0                                      # within COURSE the rest is read as ever, and the hourly check looks again
    u = unread(d)
    if not (u["code"] or u["ended"] or u["results"]):
        return "", 0
    f = [t for t in ts if t["kind"] == "follow"]
    if u["code"] and (not f or max(h for _, h in u["code"]) >= BIG):
        return "follow", 0
    return "follow", max(0, (f[-1]["t"] if f else ts[-1]["t"]) + GAP - time.time())


def elsewhere(d: Path, since: float) -> list:
    """Results other investigations logged since this one's last answer: a reason written here may be settled there."""
    at = time.strftime("%Y-%m-%d %H:%M", time.localtime(since))
    out = [(str(x.get("t")), f.parent.name, x) for f in d.parent.glob("E-*/results.jsonl") if f.parent != d for x in lab.jsonl(f)
           if str(x.get("t") or "") >= at]
    return [f"- {t} {e} {x.get('run') or ''}: {x.get('result')}" for t, e, x in sorted(out, key=lambda y: y[:2])]


def replanned(d: Path, n: str, ts: list) -> str:
    """The plan this turn reads: partner/<n>.plan, a copy (the file may change meanwhile), beside what changed since the plan an answer last had
    (12-26: a new step was read only once its code ran or its result was in). The answer's row names its copy, so a failed or killed turn moves nothing."""
    if not (d / "plan.md").is_file():
        return ""
    t, p = (d / "plan.md").read_text(errors="replace"), d / "partner"
    was = next((p / x["plan"] for x in reversed(ts) if x.get("plan") and (p / x["plan"]).is_file()), None)
    b = was.read_text(errors="replace") if was else ""
    if was and b == t:
        return ""
    (p / f"{n}.plan").write_text(t)
    if not was:
        return f"The plan as it stands: experiments/{d.name}/partner/{n}.plan (a copy of plan.md; its open steps matter)."
    (p / f"{n}.plan.diff").write_text("".join(ln if ln.endswith("\n") else ln + "\n" for ln in difflib.unified_diff(b.splitlines(True), t.splitlines(True), was.name, f"{n}.plan")))
    return (f"The plan changed since an answer last read it: experiments/{d.name}/partner/{n}.plan.diff (whole: {n}.plan). For each new or changed step: "
            "which earlier result already answers it or changes how it will be read?")


def ask(d: Path, kind: str, u: dict, ts: list, n: str = "p") -> str:
    """The turn's prompt: the principle, the partner's question, and what is new (paths and ids, never the researcher's reading)."""
    e, runs = d.name, lab.runs(d)
    p = "".join((lab.KIT / "prompts" / f).read_text() + "\n" for f in ("review_principle.md", "lab_partner.md", *(["lab_course.md"] if kind == "plan" else [])))
    out = [p.replace("@ROOT@", str(Path.cwd().resolve())).replace("@EXP@", str(d.resolve())), f"# This turn ({lab.now()})"]
    if kind == "plan":
        r = lab.ideas_done(d)
        k = lab.prior_done(d)
        changed = replanned(d, n, ts)
        first = not begun(ts)
        out.append("Start with the course (above), then what you check in a plan as the partner; one answer, the course first.\n" + ("" if first else turned(d, ts) + " ")
                   + f"The plan{', before the first GPU run' if first else ''}: {plan_of(d, n)}" + (f". {changed}" if changed and not first else "") + (f"; the blind authors' ideas it rests on: experiments/{e}/ideas/{r.name}/*/answer.md" if r else "") + (f"; the comparison with published work: experiments/{e}/prior/{k.parent.name}/answer.md" if k else "") +
                   (". The researcher waits for this answer." if first else "."))
    if kind == "follow" and (x := replanned(d, n, ts)):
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
                   "compare. `tell: yes` if that sentence claims more, less or something different than the records support. Give the supported sentence and the decisive evidence.")
    elif ts:
        mine = [t for t in ts if t["kind"] != "join"]
        out.append("Your earlier answers (open them after your own reading): " + ", ".join(f"experiments/{e}/partner/{t['n']}.md" for t in mine) if mine else
                   f"Your first turn on an investigation already under way: earlier runs are not listed. Open when you joined: {', '.join(ts[-1].get('live') or []) or 'none'}. Start with what the open and new "
                   "runs rest on, whatever its age, and the last day's results: is each compared method what it is said to be (its code and settings against its source), and can this comparison answer the question?")
        new = elsewhere(d, ts[-1]["t"])
        if new:
            out.append("Results of other investigations since then:\n" + "\n".join(new))
    return "\n\n".join(out) + "\n"


def turned(d: Path, ts: list) -> str:
    """What a later course turn is about, said to every seat."""
    was = next((t["open"][0] for t in reversed(ts) if t["kind"] == "plan" and t.get("open")), "")
    return (f"The work has turned to another question since its course was last judged. Now first: \"{moved(d, ts) or (course(d)['open'] or ['?'])[0]}\"." + (f" First at that time: \"{was}\"." if was else "")
            + " Is this what the user wants next, and what was left without an answer for it?")


def others(d: Path, n: str, why: str = "") -> dict:
    """The other seats of a course turn, started beside Codex's: {name: (process, answer file)}. Read-only, each in its own folder partner/<n>/<model>/."""
    third = "fable" if lab.gemini_off("review", 20) else "gemini"
    out = {}
    for m in ("claude", third):
        f = (d / "partner" / n / m).resolve()
        f.mkdir(parents=True, exist_ok=True)
        (f / "answer.md").unlink(missing_ok=True)             # of a killed turn with this number
        (f / "PROMPT.md").write_text((lab.KIT / "prompts" / "review_principle.md").read_text() + "\n" + (lab.KIT / "prompts" / "lab_course.md").read_text()
                                     + f"\n# This investigation ({lab.now()})\n\nProject root (read its records there): {Path.cwd().resolve()}\nInvestigation: experiments/{d.name}/ ; the plan: {plan_of(d, n)}\n{why}\n")
        cl = f'cl "{f}" "{f / "answer.md"}" "{f / "answer.json"}"'
        call = {"claude": f'CL_ROOT="$PWD" {cl}', "fable": f'CL_ROOT="$PWD" CL_MODEL=fable {cl}',
                "gemini": f'CL_ROOT="$PWD" gm "{f}" "{f / "answer.md"}" "{f / "answer.json"}" review || {{ touch "{f / "fable"}"; CL_ROOT="$PWD" CL_MODEL=fable {cl}; }}'}[m]
        cmd = ["bash", "-c", os.environ["LAB_CHECK_CMD"], "x", str(f / "answer.md")] if os.environ.get("LAB_CHECK_CMD") else ["bash", "-c", f"source scripts/kit.sh; {call}"]
        with (f / "call.log").open("w") as lf:
            q = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=lf, start_new_session=True, env={**os.environ, "KIT_NO_HOOK": "1"})
        with Path("process/calls_running.txt").open("a") as c:
            c.write(f"{q.pid} lab-partner-{d.name}-{n}-{m} {f / 'answer.md'}\n")
        out[m] = (q, f / "answer.md")
    return out


def wait(q: subprocess.Popen, s: float) -> None:
    """Until the call ends, at most s seconds; then it is ended."""
    for sig, t in ((15, max(1, s)), (9, 20)):
        try:
            q.wait(t)
            return
        except subprocess.TimeoutExpired:
            os.killpg(q.pid, sig)
    q.wait()


def gather(calls: dict, until: float) -> dict:
    """{name: answer} of the other seats once each has ended, or at `until`; a seat without an answer is named, never waited for longer."""
    out = {}
    for m, (q, f) in calls.items():
        wait(q, until - time.time())
        out[lab.NAMES["fable" if (f.parent / "fable").exists() else m]] = f.read_text(errors="replace").strip() if f.is_file() else ""
    return out


def plan_of(d: Path, n: str) -> str:
    """The plan a turn reads: its copy, or where nothing changed since the last one, or no plan was written, the file itself."""
    return next((f"experiments/{d.name}/{f}" for f in (f"partner/{n}.plan", "plan.md") if (d / f).is_file()), f"experiments/{d.name}/log.md (no plan.md)")


def turn(d: Path, kind: str) -> bool:
    ts, u = turns(d), unread(d)
    n = f"p{1 + max([int(t['n'][1:]) for t in ts] or [0])}"
    p = d / "partner"
    out, tmp = p / f"{n}.md", p / f"{n}.part"
    row = {"kind": kind, "jobs": u["jobs"], "results": u["at"], "revs": u["revs"]}   # what this call was given, not what is there when it ends
    if kind == "plan":
        row.update(course(d))
    (p / f"{n}.prompt").write_text(ask(d, kind, u, ts, n))
    cmd = ["codex", "exec", "-c", "web_search=\"live\"", "-m", "gpt-6.3-astra", "-c", "model_reasoning_effort=medium", "--sandbox", "read-only", "--skip-git-repo-check", "--json",
           "--output-last-message", str(tmp.resolve()), "-"]
    if os.environ.get("LAB_CHECK_CMD"):                       # tests: never a real model
        cmd = ["bash", "-c", os.environ["LAB_CHECK_CMD"], "x", str(tmp.resolve())]
    first, t, born = not begun(ts), "", time.time()
    calls = others(d, n, "" if first else turned(d, ts)) if kind == "plan" else {}
    for _ in range(TRIES):
        tmp.unlink(missing_ok=True)
        with (p / f"{n}.prompt").open() as i, (p / f"{n}.log").open("w") as lf:
            q = subprocess.Popen(cmd, stdin=i, stdout=lf, stderr=lf, start_new_session=True)
            with Path("process/calls_running.txt").open("a") as c:
                c.write(f"{q.pid} lab-partner-{d.name}-{n} {out}\n")
            wait(q, born + 1500 - time.time() if calls else 1500)     # a course turn: one limit for all seats, both tries
        t = tmp.read_text(errors="replace") if tmp.is_file() else ""
        if re.search(r"^\W*tell:\W*(yes|no)\b", t, re.M | re.I):
            break
        t = ""
    own, seats = bool(t), gather(calls, born + 1500)
    if any(seats.values()):
        body = {"Codex astra": t.strip(), **seats}
        tmp.write_text("\n\n".join(f"# {k}\n\n{v or 'No answer: the call failed.'}" for k, v in body.items()) + "\n")
        t = tmp.read_text()
    if kind == "plan":
        if t and not own and not first:                       # only Codex reads code and results: without its answer nothing of them is marked as read
            row = {"kind": kind, "question": row["question"], "open": row["open"], **{k: ts[-1][k] for k in ("jobs", "results", "revs", "live") if k in ts[-1]}}
    at = time.strftime("%m-%d %H:%M")
    if not t and not (kind == "plan" and first):
        (p / "failed").write_text(json.dumps({"kind": kind, "t": time.time()}))
        return False                                          # still unread: asked again after AGAIN
    (p / "failed").unlink(missing_ok=True)
    tell = not t or kind == "plan" or re.findall(r"^\W*tell:\W*(yes|no)\b", t, re.M | re.I)[-1].lower() == "yes"
    if t:
        os.replace(tmp, out)
        if kind != "close" and (own or first) and (p / f"{n}.plan").is_file():
            row["plan"] = f"{n}.plan"                         # what the next turn's plan is compared with
        lg = p / f"{n}.log"                                   # its own messages and its tokens stay (megabytes of file reads do not go into git)
        lg.write_text("".join(ln + "\n" for ln in lg.read_text(errors="replace").splitlines() if '"agent_message"' in ln or '"turn.completed"' in ln))
    else:
        out.write_text(f"No answer: the call failed {TRIES} times ({n}.log). The run may start without it.\n")
        row.update(jobs=0, results=0, revs=[])
    e, f = d.name, f"experiments/{d.name}/partner/{n}.md"
    if kind == "plan":
        lab.news(f"ENDED {at} partner {e} {n} (plan){'' if t else ' FAILED'}: read {f} whole, a user's word one of them holds against the plan comes first, even from one alone; decide the course, and write in the notebook what you take or decline and why" + (", then start the run" if first else " (no run waits for it)"))
    elif kind == "close" and tell:
        lab.news(act(e, n))
    elif tell:
        lab.news(f"ENDED {at} partner {e} {n}: it would change a conclusion or the next step: read {f} whole, decide, and write in the notebook what you take or not and why")
    # recorded after it is told: a worker killed between the two tells twice, never leaves the researcher waiting
    (p / f"{n}.json").write_text(json.dumps({**row, "t": time.time(), "tell": tell, **({} if t else {"failed": True})}) + "\n")
    if kind == "close" and not tell:
        lab.release(d, e)
        lab.log(e, f"close settled: the partner rebuilt the conclusion from the records ({n})")
    return True


def act(e: str, n: str) -> str:
    return (f"CHECK {e} {n} differs from the closing sentence: read experiments/{e}/partner/{n}.md whole, then `lab.py close {e} \"<the sentence, corrected, "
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


def gate(d: Path) -> str:
    """'' when the investigation may start a GPU run; else why not. The first time it asks for the plan's reading."""
    e = d.name
    if OFF or begun(turns(d)):
        return ""
    if ran(d):                                                # it already measures: joined before this run, so its code is new
        meet(d)
        return ""
    if not (d / "plan.md").is_file():
        return (f"{e}: write experiments/{e}/plan.md first (question, what is on record already and what is left to decide, what is measured first and against what, what each result changes, budget; what you took from "
                f"the comparison with published work and from ideas, when there are any), then run this again: Codex, Claude and Gemini judge the course from it before the first GPU run")
    (d / "partner").mkdir(exist_ok=True)
    (d / "partner" / "asked").touch()
    wake(e)
    return f"{e}: three models (Codex, Claude, Gemini or Fable) are judging the course apart, about 4 minutes; an ENDED line tells you when. Read the answers, then run this again"


if __name__ == "__main__":
    sys.exit(work(sys.argv[1]))
