#!/usr/bin/env python3
"""The partner of an investigation (user 12-22): Codex astra reads what the researcher is about to rely on, by itself, from the plan to
the close; it replaces the step review, the reading beside the researcher and the finding check for investigations opened after SINCE.
Nothing is queued: what is new is read from the investigation's own records (jobs.jsonl, results.jsonl, the closing row) past the point
the last answer reached (partner/pN.json), so a crash loses nothing. One worker per investigation (a lock); lab.py starts it at a run,
a run's end, a result and a close, and the hourly check starts it again when something is still unread.

A turn is a new call every time (12-22: a resumed thread cost more at each turn and lives on one machine). When:
  plan    before the first GPU run (the one turn the researcher waits for)
  close   at once: afresh, without the earlier answers; the conclusion is provisional and its evidence kept until it is settled
  follow  changed code, ended GPU runs and results together, at most one turn an hour; at once for the first code after the plan and
          for changed code that reserves BIG GPU-h or more
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import lab

SINCE = float(os.environ.get("KIT_PARTNER_SINCE", 1797948000))     # 2026-12-22 23:00 KST: investigations opened before it keep review / read / check until they close
GAP, BIG, TRIES, AGAIN = 3600, 4.0, 2, 3000       # AGAIN: a failed follow or close is asked again after 50 min, whatever arrives meanwhile


def on(d: Path) -> bool:
    return lab.opened(d) >= SINCE


def turns(d: Path) -> list:
    """The finished turns, oldest first: {n, kind, t, jobs, results, revs, tell, failed?, answered?}."""
    out = []
    for f in (d / "partner").glob("p*.json"):
        try:
            out.append({**json.loads(f.read_text()), "n": f.stem})
        except (OSError, ValueError):
            pass
    return sorted(out, key=lambda x: int(x["n"][1:]))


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
        if x.get("event") == "end":
            ended.append(x["run_id"])
    return {"code": code, "ended": ended, "results": res, "jobs": ja, "at": ra, "revs": revs}


def settled(d: Path) -> str:
    """Of a closed investigation: '' settled, 'running' (its closing turn has not answered yet), else the turn that differs."""
    c = [t for t in turns(d) if t["kind"] == "close"]
    return "running" if not c else "" if c[-1].get("answered") or not c[-1]["tell"] else c[-1]["n"]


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
    if not any(t["kind"] == "plan" for t in ts):
        return ("plan", 0) if (d / "partner" / "asked").is_file() else ("", 0)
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
    return [f"- {t} {e} {x.get('run') or ''}: {str(x.get('result'))[:240]}" for t, e, x in sorted(out, key=lambda y: y[:2])[-25:]]


def ask(d: Path, kind: str, u: dict, ts: list) -> str:
    """The turn's prompt: the principle, the partner's question, and what is new (paths and ids, never the researcher's reading)."""
    e, runs = d.name, lab.runs(d)
    p = "".join((lab.KIT / "prompts" / f).read_text() + "\n" for f in ("review_principle.md", "lab_partner.md"))
    out = [p.replace("@ROOT@", str(Path.cwd().resolve())).replace("@EXP@", str(d.resolve())), f"# This turn ({lab.now()})"]
    if kind == "plan":
        r = lab.ideas_done(d)
        out.append(f"The plan, before the first GPU run: experiments/{e}/plan.md" + (f"; the blind authors' ideas it rests on: experiments/{e}/ideas/{r.name}/*/answer.md" if r else "") +
                   ". The researcher waits for this answer.")
    if u["code"]:
        out.append("New or changed code behind a GPU run: " + ", ".join(f"{r} ({h:g} GPU-h)" for r, h in u["code"]) + " (code.tgz of the run; compare with the run before).")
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
        out.append("Your earlier answers (open them after your own reading): " + ", ".join(f"experiments/{e}/partner/{t['n']}.md" for t in ts))
        new = elsewhere(d, ts[-1]["t"])
        if new:
            out.append("Results of other investigations since then:\n" + "\n".join(new))
    return "\n\n".join(out) + "\n"


def turn(d: Path, kind: str) -> bool:
    ts, u = turns(d), unread(d)
    n = f"p{1 + max([int(t['n'][1:]) for t in ts] or [0])}"
    p = d / "partner"
    out, tmp = p / f"{n}.md", p / f"{n}.part"
    row = {"kind": kind, "jobs": u["jobs"], "results": u["at"], "revs": u["revs"]}   # what this call was given, not what is there when it ends
    (p / f"{n}.prompt").write_text(ask(d, kind, u, ts))
    cmd = ["codex", "exec", "-c", "web_search=\"live\"", "-m", "gpt-6.3-astra", "-c", "model_reasoning_effort=medium", "--sandbox", "read-only", "--skip-git-repo-check", "--json",
           "--output-last-message", str(tmp.resolve()), "-"]
    if os.environ.get("LAB_CHECK_CMD"):                       # tests: never a real model
        cmd = ["bash", "-c", os.environ["LAB_CHECK_CMD"], "x", str(tmp.resolve())]
    t = ""
    for _ in range(TRIES):
        tmp.unlink(missing_ok=True)
        with (p / f"{n}.prompt").open() as i, (p / f"{n}.log").open("w") as lf:
            q = subprocess.Popen(cmd, stdin=i, stdout=lf, stderr=lf, start_new_session=True)
            with Path("process/calls_running.txt").open("a") as c:
                c.write(f"{q.pid} lab-partner-{d.name}-{n} {out}\n")
            try:
                q.wait(1500)
            except subprocess.TimeoutExpired:
                os.killpg(q.pid, 15)
                q.wait()
        t = tmp.read_text(errors="replace") if tmp.is_file() else ""
        if re.search(r"^\W*tell:\W*(yes|no)\b", t, re.M | re.I):
            break
        t = ""
    at = time.strftime("%m-%d %H:%M")
    if not t and kind != "plan":
        (p / "failed").write_text(json.dumps({"kind": kind, "t": time.time()}))
        return False                                          # still unread: asked again after AGAIN
    (p / "failed").unlink(missing_ok=True)
    tell = not t or re.findall(r"^\W*tell:\W*(yes|no)\b", t, re.M | re.I)[-1].lower() == "yes"
    if t:
        os.replace(tmp, out)
        lg = p / f"{n}.log"                                   # its own messages and its tokens stay (megabytes of file reads do not go into git)
        lg.write_text("".join(ln + "\n" for ln in lg.read_text(errors="replace").splitlines() if '"agent_message"' in ln or '"turn.completed"' in ln))
    else:
        out.write_text(f"No answer: the call failed {TRIES} times ({n}.log). The run may start without it.\n")
        row.update(jobs=0, results=0, revs=[])
    e, f = d.name, f"experiments/{d.name}/partner/{n}.md"
    if kind == "plan":
        lab.news(f"ENDED {at} partner {e} {n} (plan){'' if t else ' FAILED'}: read {f} whole, write in the notebook what you take or not and why, then start the run")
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


def work(e: str) -> int:
    d = lab.exp(e)
    if not on(d):
        return 0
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
                elif not turn(d, k[0]):
                    return 1
    return 0


def wake(e: str) -> None:
    d = Path("experiments") / e
    if on(d) and due(d)[0]:
        (d / "partner").mkdir(exist_ok=True)
        with (d / "partner" / "worker.log").open("a") as lf:
            subprocess.Popen([sys.executable, str(Path(__file__).resolve()), e], stdin=subprocess.DEVNULL, stdout=lf, stderr=lf, start_new_session=True)


def gate(d: Path) -> str:
    """'' when the investigation may start a GPU run; else why not. The first time it asks for the plan's reading."""
    if any(t["kind"] == "plan" for t in turns(d)):
        return ""
    e = d.name
    if not lab.ideas_done(d):
        return (f"{e}: its first GPU run rests on an ideas round: `lab.py ideas {e}`, read the answers (gap -> hypothesis -> idea from the literature; "
                f"`no defensible gap` is an answer), then write experiments/{e}/plan.md and run this again")
    if not (d / "plan.md").is_file():
        return (f"{e}: write experiments/{e}/plan.md first (question, design, comparison, what each result changes, budget; what you took from the ideas and "
                f"why), then run this again: the partner (Codex) reads it before the first GPU run")
    (d / "partner").mkdir(exist_ok=True)
    (d / "partner" / "asked").touch()
    wake(e)
    return f"{e}: the partner (Codex) is reading plan.md, about 2 minutes; an ENDED line tells you when. Read its answer, then run this again"


if __name__ == "__main__":
    sys.exit(work(sys.argv[1]))
