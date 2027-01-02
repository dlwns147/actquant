#!/usr/bin/env python3
"""The lab (user 12-20; the only way the kit runs since 12-21): one researcher session owns an investigation from question to scored result; ideas
from other models are input, never a gate; checks sit on results, not on intentions. This script keeps the records and starts runs and
checks; it decides nothing. Run from the project root.

  lab.py new "<question>" --goal "<charter sentence it serves>" --budget <GPU-h>   -> experiments/E-NNNN/log.md (prints the id); starts `prior`
  lab.py prior new "<question>"  the comparison with published work for a candidate, before it is recommended or opened (process/prior/kN/answer.md):
                                 Codex astra and Claude Opus apart, each STOP or GO; `new` with the same words takes it over
  lab.py prior E-NNNN ["<method>" | kN]   the same for its question, or for a method (prior/kN/answer.md). Starts by itself at `new`, after the
                                 question is rewritten, and when a decision takes a method (`decide --method`); by hand to ask
                                 at once or again (kN: a failed one). GPU runs wait until it has ended, unless a later decision left that method
  lab.py prior E-NNNN kN --decide "<what you do and why>"   your decision where the two are not both GO; GPU runs wait for it
  lab.py log E-NNNN "<text>"     one dated line in its notebook (hypothesis, design, result, change of mind, a Fable or consult use)
  lab.py run E-NNNN --gpus N --hours H [--on host:gpu,... | --on host | --elsewhere "<kind>: <why>"] [--note "<why>"] [--read "<regex>"] -- <cmd...>   (argv kept as given; one quoted
                                 word = a shell line). Without --on, the project's own GPUs (`First GPUs:` line of process/sites.md) are
                                 looked at now (scripts/gpus.py): enough free -> refused with their names, unless --elsewhere "<memory | pair | stack |
                                 user>: <why>" says what keeps it off a free card
                                 --on <host>: any one card of that server: the run waits in line (first come, first served, all projects of this user) and
                                 takes a card within a minute or two of its release, by us or by others; {gpu} in the command (or $KIT_GPU in its script) is its number
                                 --on: the run owns those GPUs from start to end (a lock per host:gpu, shared by every project of this
                                 user on this machine); queued behind the `--on` run holding one, it starts when that run ends; {gpu} and $KIT_GPU are their numbers (`0,1`)
                                 starts the command detached with provenance (code_at: all investigations' code as it is, in git: `git show <code_at>:./experiments/...`; git HEAD, command, GPUs, hours) in
                                 experiments/E-NNNN/runs/rK/, a jobs.jsonl line the wait follows, a keep.jsonl row until close; refused
                                 when the reserved GPU-h would pass the budget (`lab.py budget E-NNNN <GPU-h>` raises it, logged).
  lab.py result E-NNNN "<numbers against what>" [--run rK]   every scored outcome, failures too (results.jsonl + notebook)
  (by itself, scripts/partner.py: Codex astra reads changed code, ended runs, results and the close)
  lab.py decide E-NNNN             the course of the investigation: Codex astra and Gemini Neon (without it Claude Opus), apart, say from the user's words and the results what the work rests on, what stands, what is
                                 given up and which line follows with its first tests (prompts/lab_course.md; they get nothing of yours). Also by itself (`course_due`): twelve hours after the last with new
                                 results, on a new word of the user on the direction, when the partner finds the work off its course
  lab.py decide E-NNNN iN --take "<from each answer, what you took and declined, with the evidence>" --method "<sentence>"|none   your decision after reading round iN; the sentence under `## Line` in plan.md is what it
                                 is about: GPU runs wait at the start of an investigation, when that line or the Question line becomes another, and while an answered round is not decided; every test inside the line is yours.
                                 --method: the line has a method of your own, said in one plain sentence: it is compared with published work now (`prior`), and GPU runs wait for that too
  lab.py owe E-NNNN "<what will be done, and before what>" --from "<pN | iN | user>"   a thing you take from an answer and do not do at once: it stands before you at every GPU run, before the partner and in the Resume until `--done N "<result>"` or `--drop N "<the evidence that it is not needed>"` or `--move N E-MMMM`; alone: the open ones
  lab.py decide E-NNNN --user "<their words, as in process/goal_sources.md>" --take "<...>"   the same where the user chose it themselves (--method here too)
  lab.py decide E-NNNN --method "<sentence>"|none   when the design became definite since: whether it is a method of your own
  lab.py ideas E-NNNN [--angle decision|design|outside|problem]   blind authors, one call each (Codex astra, Claude Opus, Gemini Neon, or
                                 without it Claude Fable, rotating over the angles), on a frozen packet (question, results, charter, user words,
                                 facts.md if you wrote one, papers on file, closed investigations), not the notebook: where gain is possible and how to
                                 take it. The first full round adds `problem`: one author with the goal but without the question looks for
                                 a better problem (prompts/lab_problem.md). Default all three angles; --angle for one. Input only: you decide and log what you take.
  lab.py ideas E-NNNN --judge iN [--facts <file>] [--mine <file>]   each judges all the answers of round iN, unnamed, yours of --mine among them, against
                                 what was measured since (prompts/lab_judge.md): when they disagree on what you would run, or new facts bear on them
  lab.py close E-NNNN "<what was learned>"   outcomes.jsonl row; closes at once, provisional while the partner's closing turn is
                                 open; said once more when that turn differs: the last word
                                 (its evidence kept until then)
  lab.py choose <review id> <D1|D2|both|"D1 D3"|"own: ..."> --why ".." --test ".." [--for E-NNNN] [--blocker B1=".."]   the one answer to a twice-daily review;
                                 its test and open blockers are owed by it (`owe` only for what else you take)
  lab.py track take <name> "<the user's words>" [E-NNNN ...]   a direction of work the user gave to this window beside the lead's: its act lines and
                                 its investigations (those named, and each `new` here) are this session's; again after a start that lost it.
                                 `track` lists them; `track drop <name>`: its investigations go to the lead
  lab.py ask "<question in plain Korean>" --advise "<your answer, and why>" --meanwhile "<what goes on until they answer | nothing: why>"
                                 a question only the user can answer, when you ask it: all three, one plain Korean sentence each, stand in their hourly status until
                                 `lab.py ask --answered <N>` or, when it no longer matters, `lab.py ask --drop <N> "<why>"` (process/asked.jsonl; `ask` alone lists what is open)
  lab.py tell <track | lead> "<text>"   to the project's other session, as an act line there (process/tracks_told.jsonl)
  lab.py news "<line>"           an act line to process/check_news.txt at once (the status hook gives it to the owning session)
  lab.py status [--resume]       open investigations: question, GPU-h used of budget, last entry age, runs, checks (--resume: and the
                                 last four notebook lines of each, for the session-start Resume)
"""
from __future__ import annotations

import calendar
import contextlib
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M")


def jsonl(p: Path) -> list:
    out = []
    try:
        for ln in p.read_text(errors="replace").splitlines():
            try:
                out.append(json.loads(ln))
            except ValueError:
                pass
    except OSError:
        pass
    return out


def add(p: Path, row: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(row) + "\n")


def die(msg: str) -> int:
    print(msg, file=sys.stderr)
    return 1


def exp(e: str) -> Path:
    d = Path("experiments") / e
    if not re.fullmatch(r"E-\d+", e) or not (d / "log.md").is_file():
        raise SystemExit(f"{e}: no investigation (experiments/{e}/log.md); `lab.py new` opens one")
    return d


def log(e: str, text: str) -> None:
    with (exp(e) / "log.md").open("a") as f:
        f.write(f"- {now()} {text.strip()}\n")


def new(q: str, goal: str, budget: float) -> int:
    if not Path("CHARTER.md").exists():
        return die("lab.py: run it from the project root")
    q = " ".join(q.split())
    ns = [int(m.group(1)) for p in Path("experiments").glob("E-*") if (m := re.fullmatch(r"E-(\d+)", p.name))]
    n = (max(ns) if ns else 0) + 1
    while True:                                               # the number is taken by the folder: two sessions may open one at once
        e = f"E-{n:04d}"
        d = Path("experiments") / e
        try:
            d.mkdir(parents=True)
            break
        except FileExistsError:
            n += 1
    for t in sorted(mine())[:1]:                              # before anything of it can end
        with tracks_edit() as ts:
            ts[t]["exps"].append(e)
    for s in ("code", "runs", "prior"):
        (d / s).mkdir(parents=True, exist_ok=True)
    (d / "log.md").write_text(f"# {e} (lab investigation)\n- Question: {q.strip()}\n- Goal line: {goal.strip()}\n"
                              f"- Budget: {budget:g} GPU-h\n- Opened: {now()}\n"
                              f"- Storage: <any storage>/{e}/ (and {e}_<name>/) is temporary, whatever lies in it: it goes a day after the close. What must outlive it (answers and per-item scores a claim rests on, "
                              f"a build a later test needs) goes to experiments/{e}/ or into its keep/\n\n## Notebook\n")
    print(e)
    print(f"next: experiments/{e}/plan.md (Open decisions first; what is on record already and what is left to decide, what is measured first, against what, what each result changes); `lab.py decide {e} --mine <your own answer>` before the first GPU run: three models say apart what to do. "
          f"`lab.py ideas {e}` when a loss or a cause is in hand, or earlier if you want it", file=sys.stderr)
    had = next((k for k in prior_dirs(PRIOR_NEW)[::-1] if head_of(k) == f"Question: {q}" and (k / "ended").is_file() and verdicts(k)), None)
    if had:                                                   # compared as a candidate: not asked twice
        shutil.copytree(had, d / "prior" / "k1")
        if (had / "decision.md").is_file():
            log(e, f"decision on prior k1 ({said(had)}), made as a candidate: {(had / 'decision.md').read_text(errors='replace').strip()}")
        print(f"its comparison {had} is prior/k1 here ({said(had)})", file=sys.stderr)
    elif not os.environ.get("KIT_NO_PRIOR"):
        prior(e)
    return 0


def hook():
    """hooks/status-hook.py, the home of who a session is (leases) and whose an act line is."""
    import importlib.util
    if "status_hook" not in sys.modules:
        sp = importlib.util.spec_from_file_location("status_hook", KIT / "hooks" / "status-hook.py")
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        sys.modules["status_hook"] = m
    return sys.modules["status_hook"]


@contextlib.contextmanager
def tracks_edit():
    """process/tracks.json, read, changed and written under one lock."""
    import fcntl
    with open("process/owner.lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        ts = hook().tracks(".")
        yield ts
        tmp = Path(f"process/tracks.json.tmp{os.getpid()}")
        tmp.write_text(json.dumps(ts, indent=1, ensure_ascii=False) + "\n")
        os.replace(tmp, "process/tracks.json")


def mine() -> set:
    """The tracks of the session this command runs in (none: the lead, or no session at all)."""
    if not Path("process/tracks.json").is_file():
        return set()
    return hook().claim(".", hook().session_pid(), hook().clean(os.environ.get("CLAUDE_CODE_SESSION_ID")))


def track_of(e: str) -> str:
    return next((n for n, t in hook().tracks(".").items() if e in t.get("exps", [])), "") if Path("process/tracks.json").is_file() else ""


def not_lead() -> bool:
    """Another open session is the project's lead (two sessions answered one review with D1 and D2, 12-21)."""
    pid, o = hook().session_pid(), hook().lease("process/owner.json")
    if not pid or not o or hook().is_pid(o, pid):
        return False
    return hook().lives(o) or (o.get("sid") != hook().clean(os.environ.get("CLAUDE_CODE_SESSION_ID"))      # gone a moment ago: it is only opening again
                               and time.time() - float(o.get("gone") or o.get("renewed") or 0) < hook().AWAY_S)


def stands() -> bool:
    """This session's track answers for the project while its lead has no session (hooks/status-hook.py stand)."""
    return hook().stand(".") in mine()


def not_answerer() -> str:
    """'' or why this session does not answer the project's reviews."""
    return 'the project reviews are the lead\'s to answer; what you want it to weigh: `lab.py tell lead "<text>"`' if mine() and not stands() or not_lead() else ""


def not_yours(c: str, e: str) -> str:
    """'' or why this session does not do `c` on that investigation: another living session has it (user 12-26)."""
    if not Path("process/tracks.json").is_file() or not hook().session_pid():
        return ""
    t, me_ = track_of(e), mine()
    if t in me_ or not t and not me_:
        return ""
    if not t and c in ("log", "result", "close") and stands():     # what is owed on it, not its research
        return ""
    if not t:
        return f'{e} is the lead\'s, this session has track {", ".join(sorted(me_))}: `lab.py tell lead "<what you ask>"`'
    if hook().lives(hook().lease(hook().track_file(".", t))):
        return f'{e} is of track {t}, which another session works on: `lab.py tell {t} "<what you ask>"`'
    return (f"{e} is of track {t}, which has no session now: its research waits for one (`lab.py track take {t}` in the window the user gives it); "
            f"only when the user says it comes back here: `lab.py track drop {t}`") if c in ("run", "ideas", "decide") else ""


def tell(whom: str, text: str, by: str = "") -> int:
    """A word to the project's other session: a record, and an act line there (the hourly check repeats it for TOLD_H hours, each session is given it once)."""
    if whom != "lead" and whom not in hook().tracks(".") or not text.strip():
        return die(f'lab.py tell <{" | ".join(["lead", *hook().tracks(".")])}> "<text>"')
    r = {"t": time.time(), "to": "" if whom == "lead" else whom, "from": by or ", ".join(sorted(mine())), "text": " ".join(text.split())}
    add(Path("process/tracks_told.jsonl"), r)
    news(told_text(r))
    return 0


TOLD_H = 72


def told_text(r: dict) -> str:
    return (f"TOLD {'[track ' + r['to'] + '] ' if r['to'] else ''}{time.strftime('%m-%d %H:%M', time.localtime(r['t']))} "
            f"(from {'track ' + r['from'] if r['from'] else 'the lead'}): {r['text']}")


def told() -> list:
    ts = hook().tracks(".")
    return [told_text(r) for r in jsonl(Path("process/tracks_told.jsonl")) if time.time() - r["t"] < TOLD_H * 3600 and said_to(ts, r)]


def said_to(ts: dict, r: dict) -> bool:
    """To the lead, or to a track as it is now (not to an ended one of the same name)."""
    return not r["to"] or r["to"] in ts and r["t"] >= ts[r["to"]].get("since", 0)


def track(r: list) -> int:
    """take / drop / list. The record (process/tracks.json) goes with git; who works on it now is a lease (process/track_<name>.json) like process/owner.json."""
    h = hook()
    if not r:
        for n, t in h.tracks(".").items():
            print(f"{n}: {', '.join(t['exps']) or 'no investigation yet'}; {'its session is open' if h.lives(h.lease(h.track_file('.', n))) else 'no session now'}")
        return 0
    c, n = r[0], r[1] if len(r) > 1 else ""
    if (c, n) == ("take", "lead"):                       # the user says which window leads: the one that had it gets its news no more
        pid, sid = h.session_pid(), h.clean(os.environ.get("CLAUDE_CODE_SESSION_ID"))
        with tracks_edit():
            if not pid or h.held(".", pid, sid):
                return die("lab.py track take lead: in the session that is to lead the project, one without a track")
            h.renew("process/owner.json", sid, pid)
        print("this session is the project's lead now; tell the user the other window no longer gets the news")
        return 0
    if c not in ("take", "drop") or not re.fullmatch(r"[A-Za-z0-9][\w-]*", n) or n == "lead":
        return die('lab.py track [take <name> "<the user\'s words>" [E-NNNN ...] | drop <name>]')
    if not Path("CHARTER.md").exists():
        return die("lab.py: run it from the project root")
    pid, sid, f = h.session_pid(), h.clean(os.environ.get("CLAUDE_CODE_SESSION_ID")), h.track_file(".", n)
    Path("process").mkdir(exist_ok=True)
    es = [x for x in r[2:] if re.fullmatch(r"E-\d+", x)]
    what = " ".join(x for x in r[2:] if x not in es).strip()
    for e in es:
        exp(e)
    with tracks_edit() as ts:
        cur = h.lease(f)
        if cur and h.lives(cur) and not h.is_pid(cur, pid):
            return die(f"track {n}: another open session has it")
        if c == "drop":
            if n not in ts:
                return die(f"no track {n}")
            gone = ts.pop(n)
            Path(f).unlink(missing_ok=True)
        else:
            if not pid:
                return die("lab.py track take: run it in the session that will work on it")
            if h.is_pid(h.lease("process/owner.json"), pid):
                return die("this session is the project's lead: open another window (or tab) at the same folder and take the track there")
            if n not in ts and not what:
                return die(f'lab.py track take {n} "<the user\'s words>" [E-NNNN ...]')
            for o, t in ts.items():
                if o != n and set(es) & set(t["exps"]):
                    return die(f"{', '.join(sorted(set(es) & set(t['exps'])))}: of track {o}")
            if other := h.held(".", pid, sid) - {n}:
                return die(f"this session has track {', '.join(other)}: one each")
            t = ts.setdefault(n, {"exps": [], "since": time.time()})
            t.pop("what", None)                          # once a summary of the user's words, shown long after they had changed (12-27)
            t["exps"] = t["exps"] + [e for e in es if e not in t["exps"]]
            h.renew(f, sid, pid)
    if c == "drop":
        news(drop=f"TOLD [track {n}]")
        return tell("lead", f"track {n} has ended; yours now: {', '.join(gone['exps']) or 'no investigation'}", by=n)
    print(f"this session has track {n}: {', '.join(t['exps']) or 'no investigation yet (`lab.py new` here adds its own)'}. CLAUDE.md, \"Two sessions at once\", says what is yours")
    for x in jsonl(Path("process/tracks_told.jsonl")):
        if x["to"] == n and said_to(hook().tracks("."), x):
            print(told_text(x))
    return tell("lead", f"another session works on track {n} from now on{': ' + what if what else ''}; {', '.join(t['exps']) or 'no investigation yet'}. Leave it to that session", by=n)


def asked(d: Path) -> tuple:
    """The question and the goal sentence, as the notebook's head has them now."""
    t = (d / "log.md").read_text(errors="replace")
    q, g = re.search(r"^- Question: (.*)", t, re.M), re.search(r"^- Goal line: (.*)", t, re.M)
    return (q.group(1) if q else "?"), (g.group(1) if g else "?")


def settings(d: Path) -> str:
    """The `## Settings` of the plan, whole: what is held fixed under the comparison, with where each comes from."""
    m = re.search(r"^## Settings[^\n]*\n(.*?)(?=^## |^# |\Z)", (d / "plan.md").read_text(errors="replace") if (d / "plan.md").is_file() else "", re.M | re.S)
    return f"\n## Settings it is tested under\n{m.group(1).strip()}\n" if m and m.group(1).strip() else ""


def start(cmd: list, p: Path, kind: str, e: str, k: str) -> None:
    """A model call of an investigation, detached, on the packet p: its end line comes from the wrapper, its pid is in calls_running.txt."""
    if os.environ.get("LAB_CHECK_CMD"):                       # tests: never a real model
        cmd = ["bash", "-c", os.environ["LAB_CHECK_CMD"], "x", str((p / "answer.md").resolve())]
    with (p / "call.log").open("w") as lf:
        proc = subprocess.Popen(wrap(cmd, kind, e, k), stdin=subprocess.DEVNULL, stdout=lf, stderr=lf, start_new_session=True,
                                env={**os.environ, "KIT_NO_HOOK": "1"})
    with Path("process/calls_running.txt").open("a") as c:
        c.write(f"{proc.pid} lab-{kind}-{e}-{k.replace('/', '-')} {(p / 'answer.md')}\n")


PRIOR_NEW = Path("process/prior")                          # comparisons of candidates that have no investigation yet
SEATS = {"codex": "Codex", "claude": "Claude"}
PRIOR_DEAD = 1800                                         # s: a comparison with no end line after this was killed


def prior_dirs(base: Path) -> list:
    """The comparisons under base, oldest first. Only those with two seats: the one-call checks before 12-24 hold nothing back."""
    return sorted((k for k in base.glob("k*") if (k / "codex").is_dir()), key=lambda k: int(k.name[1:]))


def head_of(k: Path) -> str:
    return (k / "question.md").read_text(errors="replace").partition("\n")[0] if (k / "question.md").is_file() else ""


def verdicts(k: Path) -> dict:
    """{"Codex": "STOP" | "GO"} of the seats that answered; an error message or an answer without a verdict is none."""
    out = {}
    for s, name in SEATS.items():
        f = k / s / "answer.md"
        if f.is_file() and (m := re.search(r"VERDICT\W+(STOP|GO)\b", f.read_text(errors="replace"))):
            out[name] = m.group(1)
    return out


def said(k: Path) -> str:
    v = verdicts(k)
    return ", ".join(f"{n} {v.get(n, 'gave no answer')}" for n in SEATS.values())


def prior_end(k: Path) -> None:
    """The comparison is over: the answers of both seats in one file, and the end mark."""
    v = verdicts(k)
    if v:
        (k / "answer.md").write_text("".join(f"# {n}: {v.get(n, 'no answer')}\n" + ((k / s / "answer.md").read_text(errors="replace").strip() + "\n\n" if n in v else "\n")
                                             for s, n in SEATS.items()))
    (k / "ended").write_text(now() + "\n")


def prior_done(d: Path) -> Path | None:
    """The answer of the newest comparison of the question as it is worded now; None while it runs, failed or the question was rewritten."""
    ks = [k for k in prior_dirs(d / "prior") if head_of(k) == f"Question: {asked(d)[0]}"]
    return ks[-1] / "answer.md" if ks and (ks[-1] / "answer.md").is_file() else None


def same_method(m: str) -> str:
    return " ".join(m.split()).lower()


def prior_gate(d: Path) -> str:
    """'' when a GPU run may start: every comparison (the present question, each method) has ended and, where the two are not both GO, the
    researcher has written a decision. What failed or was killed is asked once more by itself; then that too is the researcher's decision.
    A method that a later decision left is not waited for (12-31: a ready measurement stood 34 min behind the comparison of a method already given up); its verdict, once there, is still answered."""
    if os.environ.get("KIT_NO_PRIOR"):
        return ""
    e, q, last, n = d.name, f"Question: {asked(d)[0]}", {}, {}
    heads = [head_of(k) for k in (d / "prior").glob("k*")]
    if q not in heads and any(h.startswith("Question: ") for h in heads):
        prior(e)                                              # rewritten since: compared now, not at the next hourly check
    for k in prior_dirs(d / "prior"):
        h = head_of(k)
        if h.startswith("Method: ") or h == q:
            last[h], n[h] = k, n.get(h, 0) + 1
    dec = jsonl(d / "decided.jsonl")
    row = (dec or [{}])[-1]
    force = [x for x in dec if x.get("covers") == row.get("covers")]       # the decision in force, from when it was made: its steps taken up since add rows, and one may be returned to
    ours = {same_method(x["method"]) for x in force if x.get("method")}
    try:
        at = time.mktime(time.strptime(str((force or [{}])[0].get("t")), "%Y-%m-%d %H:%M"))
    except ValueError:
        at = 0
    for h, k in last.items():
        if (k / "decision.md").is_file():
            continue
        if h != q and "method" in row and same_method(h.partition(": ")[2]) not in ours and (k / "question.md").stat().st_mtime < at and not ((k / "ended").is_file() and verdicts(k)):
            continue
        if not (k / "ended").is_file() and time.time() - (k / "question.md").stat().st_mtime < PRIOR_DEAD:
            return f"{e}: Codex and Claude are comparing with published work (prior/{k.name}: {h}), 2 to 5 minutes; an ENDED line tells you when. Read it, then run this again"
        if not (k / "ended").is_file():                        # killed (a reboot): what it wrote counts
            prior_end(k)
        v = verdicts(k)
        if not v and n[h] < 2:
            prior(e, k.name)
            return f"{e}: the comparison prior/{k.name} failed; it is asked once more (an ENDED line tells you when), then run this again"
        if not v:
            return (f"{e}: the comparison prior/{k.name} failed twice ({h}): see prior/{k.name}/call.log; `lab.py prior {e} {k.name}` asks again, or "
                    f'`lab.py prior {e} {k.name} --decide "<why it goes on without one>"`')
        if set(v.values()) != {"GO"} or len(v) < len(SEATS):
            return (f"{e}: prior/{k.name} ({said(k)}): {h}\nread prior/{k.name}/answer.md, weigh both and decide (take the published answer or method, change the claim, "
                    f'set it aside, or go on for a loss that remains): `lab.py prior {e} {k.name} --decide "<what you do and why>"`, then run this again')
    return ""


def decide(e: str, k: str, what: str) -> int:
    p = (PRIOR_NEW if e == "new" else exp(e) / "prior") / k
    if not re.fullmatch(r"k\d+", k) or not (p / "question.md").is_file():
        return die(f"{e}: no comparison {k}")
    if not what.strip():
        return die(f'lab.py prior {e} {k} --decide "<what you do and why>"')
    if not (p / "ended").is_file():
        return die(f"{e} {k}: still being compared; decide with both answers in view (an ENDED line tells you when)")
    (p / "decision.md").write_text(f"{now()} {what.strip()}\n")
    if e != "new":                                       # a candidate has no notebook yet: `new` writes the line when it takes the comparison over
        log(e, f"decision on prior {k} ({said(p)}): {what.strip()}")
    return 0


def compared() -> dict:
    """{paper: {id, says: [what each comparison with published work wrote about it, its place]}} of the whole project, candidates included: this is where papers are put on file since lab mode
    (12-31: near.md read only map.jsonl, which nothing writes any more; the strongest rival, found on 12-28, reached no decision until a review named it)."""
    out: dict = {}
    for f in sorted([*Path("experiments").glob("E-*/prior/k*/answer.md"), *PRIOR_NEW.glob("k*/answer.md")], key=lambda f: f.stat().st_mtime, reverse=True):
        for b in re.split(r"\n\s*\n|\n(?=(?:[-*•]|\d+[.)]) )|\n(?=[^\n|]{3,90}\| ?(?:same|part|different)\b)", re.sub(r"```\w*", "", f.read_text(errors="replace"))):      # a paragraph, or one item of a list with what is under it
            ids = lambda x: list(dict.fromkeys(re.findall(r"(?<![\d.])\d{4}\.\d{5}(?!\d)", x))) or [x.rstrip("./") for x in re.findall(r"https?://[^\s)>\]\"',;`]+", x)[:1]]
            for x in [b] if len(ids(b)) <= 3 else b.splitlines():        # an index of many papers says something of each only line by line
                if len(ids(x)) <= 3 and len(re.sub(r"\[[^\]]*\]\([^)]*\)|https?://\S+|[\W\d_]", "", x)) > 60:             # more than a bare link
                    for k in ids(x):                                     # the verdict on another question is left out: the next reader gives its own
                        out.setdefault(k, {"id": k, "says": []})["says"].append((re.sub(r"\bVERDICT\W+(?:STOP|GO)\b\W*", "", " ".join(x.split())), str(f.parent)))
    return out


def near(core: str, to: Path, n: int = 40) -> None:
    """near.md: the papers the project has on file nearest to a sentence by its words (BM25): what the comparisons with published work found (`compared`) and the rows of knowledge/literature/map.jsonl
    (12-23: the overlapping paper was on file and nobody read the file; 40, since it ranked 8th to 19th)."""
    import collections
    import math
    recs: dict = compared()
    for r in jsonl(Path("knowledge/literature/map.jsonl")):
        if isinstance(r, dict):
            i = str(r.get("id") or r.get("title"))
            recs.setdefault(re.sub(r"^arxiv:|v\d+$", "", i, flags=re.I), {"id": i}).update({k: v for k, v in r.items() if v})
    if not recs:
        return
    tok = lambda x: re.findall(r"[a-z]+", x.lower())
    docs = {i: collections.Counter(tok(json.dumps([v for k, v in r.items() if k != "says"] + [t for t, _ in r.get("says", [])]))) for i, r in recs.items()}
    df = collections.Counter(w for c in docs.values() for w in c)
    size = {i: sum(c.values()) for i, c in docs.items()}
    mean = sum(size.values()) / len(docs)
    words = set(tok(core))
    score = {i: sum(math.log(1 + (len(docs) - df[w] + .5) / (df[w] + .5)) * c[w] * 2.2 / (c[w] + 1.2 * (.25 + .75 * size[i] / mean))
                    for w in words if c[w]) for i, c in docs.items()}
    idf = lambda t: sum(math.log(1 + (len(docs) - df[w] + .5) / (df[w] + .5)) for w in words & set(tok(t))) / (20 + len(tok(t))) ** .5

    def row(r: dict) -> str:                              # of what was said of a paper the statement nearest to the question, whole; where the others stand
        says = sorted(r.get("says", []), key=lambda x: -idf(x[0]))
        at: dict = {}
        for p in dict.fromkeys(p for _, p in says[1:] if p != says[0][1]):
            at.setdefault(p.rpartition("/")[0], []).append(p.rpartition("/")[2])
        return (f"- {r['id']}" + (f" | {r.get('title')} | {r.get('date')} | {r.get('result')} | assumes: {r.get('assumption')} | open: {r.get('open')}" if r.get("title") else "") + "\n"
                + (f"  - {says[0][1]}: {says[0][0]}\n" + (f"  - also in {'; '.join(f'{x}/ ' + ' '.join(ks) for x, ks in at.items())}\n" if at else "") if says else ""))
    rank = [row(recs[i]) for i in sorted(score, key=lambda x: -score[x])]
    to.write_text("# Papers the project already has on file, nearest first (under a paper: what a comparison with published work said of it, the statement nearest to the question; its answer.md, and those of the others named, hold the rest)\n" + "".join(rank[:n])
                  + (f"({len(rank) - n} more on file, less near by their words: near_rest.md beside this file)\n" if len(rank) > n else ""))
    if len(rank) > n:
        to.with_name("near_rest.md").write_text("".join(rank[n:]))


def prior(e: str, what: str = "") -> int:
    """The question, or the method `what` (kN: what kN asked), compared with published work: who already does it, and what is still lost with the
    best of it? Codex and Claude apart, each with nothing else to do, STOP or GO (12-24, work/1224-verify: one call with a middle verdict gave the
    middle one 22 of 25 times and stopped nothing). e "new": a candidate without an investigation."""
    if e == "new":
        base, g = PRIOR_NEW, ""
        head = f"Question: {' '.join(what.split())}"
        if not what.strip():
            return die('lab.py prior new "<question>"')
    else:
        d = exp(e)
        base, (q, g) = d / "prior", asked(d)
        head = f"Settings: what the plan holds fixed under the comparisons of: {q}" if what == "settings" else f"Method: {' '.join(what.split())}" if what else f"Question: {q}"
    if re.fullmatch(r"k\d+", what.strip()):
        if not head_of(base / what.strip()):
            return die(f"{e}: no comparison {what}")
        head = head_of(base / what.strip())
    n = 1 + max([int(k.name[1:]) for k in base.glob("k*")] or [0])
    while True:                                          # the number is taken by the folder: the researcher and the hourly check may ask at once
        p = base / f"k{n}"
        try:
            p.mkdir(parents=True)
            break
        except FileExistsError:
            n += 1
    (p / "question.md").write_text(head + "\n" + (f"Goal it serves: {g}\n" if g else "") + (settings(exp(e)) if e != "new" else ""))
    if e == "new" and mine():
        (p / "track").write_text(sorted(mine())[0] + "\n")       # its end line goes to the session that asked
    near(head, p / "near.md")
    for s in SEATS:                                       # a folder each: neither sees the other's answer
        (p / s).mkdir()
        for f in ("question.md", "near.md", "near_rest.md"):
            if (p / f).is_file():
                shutil.copy(p / f, p / s / f)
        (p / s / "PROMPT.md").write_text((KIT / "prompts" / "lab_prior.md").read_text())
    at = shlex.quote(str(p.resolve()))
    start(["bash", "-c", f'source scripts/kit.sh; P={at}; CL_MODEL=opus cl "$P/claude" "$P/claude/answer.md" "$P/claude/answer.json" & '
                         'cx "$P/codex" "$P/codex/answer.md" "$P/codex/answer.jsonl"; wait'], p, "prior", e, p.name)
    print(f"comparison with published work {p.name} started (Codex and Claude, apart): {p}/answer.md in 2 to 5 minutes (ENDED line)", file=sys.stderr)
    return 0


def look(e: str) -> int:
    """The comparisons an investigation owes by its records: the question rewritten since, and once the plan's settings. Started by the hourly check. A method is compared when it is
    chosen (`decide --take ... --method`): until 12-30 a small model guessed it hourly from the notebook, and 26 comparisons of 12 hours, most of them of plain measurements, changed no run."""
    import fcntl
    d = exp(e)
    (d / "prior").mkdir(exist_ok=True)
    with (d / "prior" / "lock").open("a") as lk:
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return 0
        heads = [head_of(k) for k in (d / "prior").glob("k*")]
        if f"Question: {asked(d)[0]}" not in heads and any(h.startswith("Question: ") for h in heads):     # one never asked about its question is not asked now
            prior(e)
        if settings(d):                                       # once, when the plan first has them (each later method is asked with them as they are then); again when a reader did not answer
            ks = [k for k in prior_dirs(d / "prior") if head_of(k).startswith("Settings: ")]
            if ks and not (ks[-1] / "ended").is_file() and time.time() - (ks[-1] / "question.md").stat().st_mtime > PRIOR_DEAD:
                prior_end(ks[-1])
            if not ks or len(ks) < 2 and (ks[-1] / "ended").is_file() and len(verdicts(ks[-1])) < len(SEATS):
                prior(e, "settings")
    return 0


def look_soon(e: str) -> None:
    if not os.environ.get("KIT_NO_PRIOR"):
        subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "look", e], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)


def tell_partner(e: str) -> None:
    import partner
    partner.wake(e)


def budget_of(d: Path) -> float:
    t = (d / "log.md").read_text(errors="replace")
    b = re.findall(r"^- (?:Budget|\S+ \S+ budget ->):? ?([\d.]+) GPU-h", t, re.M)
    return float(b[-1]) if b else 0.0


def runs(d: Path) -> dict:
    last = {}
    for x in jsonl(d / "jobs.jsonl"):
        if x.get("run_id"):
            last[x["run_id"]] = {**last.get(x["run_id"], {}), **x}
    return last


LIVE = (None, "running", "launched")


def gpus(x: dict) -> float:
    """The GPU count of a run record ("2", 2, "1xRTX6000ADA"); 0 when none is said (`gpu` is a device index, never a count)."""
    m = re.match(r"\s*(\d+(?:\.\d+)?)", str(x.get("gpus") or ""))
    return float(m.group(1)) if m else 0.0


def run_state(x: dict) -> tuple:
    """(state, hours) of a run from its record alone (jobs.jsonl: the launch row merged with what watch.py --reconcile, the one
    writer of ends, appended): ("live", None) while it runs, ("ended", h) with its measured hours, ("unknown", None) when it
    ended with no time on record or cannot be observed (no log, pid or job: a hand-written row). Every reader uses this."""
    if x.get("status") in LIVE:
        return ("live", None) if x.get("log") or x.get("pid") or x.get("job_id") else ("unknown", None)
    g = gpus(x)
    if x.get("gpu_h") is not None and g:
        return "ended", float(x["gpu_h"]) / g
    if x.get("start") and x.get("end"):
        return "ended", max(0, int(x["end"]) - int(x["start"])) / 3600
    return "unknown", None


def hours_used(x: dict) -> float | None:
    """None while the run lives; its measured hours when ended (run_state); an unknown end counts its reservation."""
    st, h = run_state(x)
    return None if st == "live" else h if h is not None else float(x.get("hours") or 0)


def used(d: Path) -> float:
    """GPU-h of every run of the investigation: an ended run its measured hours, a running one its reservation."""
    s = 0.0
    for x in runs(d).values():
        if run_state(x)[0] == "ended" and x.get("gpu_h") is not None:
            s += float(x["gpu_h"])                       # what its jobs were allocated, whatever --gpus said
            continue
        g = gpus(x)
        h = hours_used(x)
        s += g * (h if h is not None else float(x.get("hours") or 0))
    return s


def code_rev(d: Path, line: str) -> str:
    """Which code a run stands on: its own code/ and that of every other investigation its command names (qtopics 12-26: 29 runs of E-0573 ran
    E-0572's scripts and had an empty record). The partner reads new code when this changes."""
    h = hashlib.sha256()
    for n in [d.name, *sorted({x for x in re.findall(r"([\w.-]+)/code\b", line) if x != d.name})]:
        c = d.parent / n / "code"
        for p in sorted(c.rglob("*")) if c.is_dir() else []:
            if p.is_file() and os.access(p, os.R_OK):
                h.update(("" if n == d.name else n + "/").encode() + str(p.relative_to(c)).encode() + b"\0" + p.read_bytes())
    return h.hexdigest()[:16]


def code_at() -> str:
    """The project's code as it is now, every experiments/*/code, kept in its own git (user 12-26): a commit on refs/kit/code/<host>-<folder>, beside the
    branch and the index of the researcher, so the same file is stored once and `git show` / `git diff` read it. The hourly commit alone misses what ran
    and changed within the hour. Never pushed (a project may ignore its experiments/ on purpose). "" = not kept, said on stderr."""
    import fcntl
    git = lambda *a, inp=None, **env: subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.safecrlf=false", *a], input=inp, capture_output=True, check=True, timeout=300,
                                                     env={**os.environ, **{f"GIT_{w}_{k}": v for w in ("AUTHOR", "COMMITTER") for k, v in (("NAME", "kit"), ("EMAIL", "kit@localhost"))}, **env}).stdout
    try:
        slug = re.sub(r"[^\w-]+", "-", f"{socket.gethostname().split('.')[0]}-{git('rev-parse', '--show-prefix').decode().strip().strip('/') or 'root'}")
        ref, ix = f"refs/kit/code/{slug}", os.path.abspath(git("rev-parse", "--git-path", f"kit-code-{slug}.index").decode().strip())
        with open(ix + ".flock", "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            files = {os.fsencode(p) for c in Path("experiments").glob("*/code") if not (c.is_symlink() or c.parent.is_symlink())      # git takes nothing behind a link:
                     for a, _, fs in os.walk(c) if not {"__pycache__", ".git"} & set(Path(a).parts)                                    # what it names is kept at its own place
                     for p in (Path(a, f) for f in fs if f != ".git") if not p.is_symlink() and p.is_file() and os.access(p, os.R_OK) and p.stat().st_size < 20_000_000}
            gone = set(git("ls-files", "-z", GIT_INDEX_FILE=ix).split(b"\0")) - {b""} - files          # deleted, or grown past what is kept
            for how, fs in (("--force-remove", gone), ("--add", files)):
                if fs:
                    git("update-index", how, "-z", "--stdin", inp=b"\0".join(sorted(fs)) + b"\0", GIT_INDEX_FILE=ix)
            tree = git("write-tree", GIT_INDEX_FILE=ix).decode().strip()
            had = subprocess.run(["git", "rev-parse", "-q", "--verify", ref], capture_output=True, text=True).stdout.strip()
            if had and git("rev-parse", f"{had}^{{tree}}").decode().strip() == tree:
                return had
            c = git("commit-tree", tree, *(["-p", had] if had else []), "-m", f"code at the start of a run, {now()}").decode().strip()
            git("update-ref", ref, c)
            return c
    except (OSError, subprocess.SubprocessError) as x:
        print(f"lab.py: the code of this run is NOT kept: {(getattr(x, 'stderr', b'') or str(x).encode()).decode(errors='replace').strip()[-300:]}", file=sys.stderr)
        return ""


WHY_NOT = ("memory", "pair", "stack", "user")      # what can keep a run off a free card; "busy" is never said, it is looked at


def first_gpus(n: int, elsewhere: str = "") -> tuple:
    """(refusal, what was seen) for a run that names no GPU: our own servers come before the shared queue, and every launch looks (scripts/gpus.py), whatever
    is said about them (12-24 on: 358 of 612 launches gave a reason and nobody looked). A reason counts only against cards that are free, and only of WHY_NOT."""
    import gpus
    bad = gpus.servers()[2]
    if bad:
        return f"process/sites.md, `First GPUs:` line not readable: {bad[0]} (<host> :: <gpus, 0-3,5> :: <ssh command> [:: paused <why>])", ""
    said, seen = elsewhere.split(":")[0].strip().lower() in WHY_NOT and ":" in elsewhere, []
    for s in gpus.look():
        free, h = s["free"], s["host"]
        q = len(gpus.line(h))                                  # runs of ours in line there take a free card within a minute: theirs, not this one's
        if s["err"]:
            seen.append(s["err"] + "; looked at again at the next run")
        elif len(free) - q >= n and not said:
            return (f"{h} comes first and has GPU {', '.join(map(str, free))} free now: start it there with `--on {','.join(f'{h}:{i}' for i in free[:n])}`"
                    + (f" (or `--on {h}`: any card)" if n == 1 else "") + ', or say what keeps it off a free card: `--elsewhere "<kind>: <why>"`, kind = memory (needs more than '
                    "the card has), pair (its comparison runs on another GPU type), stack (does not run there), user (their word); that its cards are taken is never one: this look just saw them"), ""
        else:
            seen.append(f"{h}: {len(free)} of {len(free + s['ours'] + s['other'])} GPUs free" + (f" ({', '.join(map(str, free))})" if free else "") + f", {n} needed"
                        + (f"; not there: {elsewhere}" if len(free) - q >= n else f"; {q} of ours wait there" if q else ""))
    return "", "; ".join(seen)


def job_env(to: Path) -> dict:
    """What a run's command finds in its environment: the kit's sbatch and kjob first on PATH, and where this run's outputs go."""
    return {"KIT_ROOT": str(Path.cwd()), "KIT_RUN_DIR": str(to.resolve()), "KIT_JOB_ONLY": "1",      # its Slurm jobs start with kjob, whenever it was opened (user 12-27)
            "PATH": f"{HERE / 'slurm'}{os.pathsep}{os.environ.get('PATH', '')}"}


def says(line: str) -> str:
    """A run's command and the text of every file it names."""
    return "\n".join([line, *(Path(w).read_text(errors="replace") for w in dict.fromkeys(re.findall(r"[^\s'\"=;|&()<>]+", line))
                              if len(w) < 200 and Path(w).is_file() and os.access(w, os.R_OK) and Path(w).stat().st_size < 20_000_000)])


def readout(e: str, k: str) -> int:
    """What an ended run has for its reader (its ENDED line brings it: hooks/status-hook.py whole): the read.txt its command wrote; else, of each of its logs, the lines its `--read` names, whole, or
    where none does its last three; of a run that did not end well the last ten as well."""
    import collections
    r = exp(e) / "runs" / k
    for x in ("read.txt", "out/read.txt"):
        if (r / x).is_file():
            print((r / x).read_text(errors="replace"))
            return 0
    row = runs(exp(e)).get(f"{e}-{k}") or {}
    want, bad = row.get("read"), row.get("status") not in ("done", "running", "cancelled")
    for f in sorted({*r.glob("*.log"), *r.glob("*.out"), *([r / "log.txt"] if (r / "log.txt").is_file() else [])}, key=lambda f: (f.name == "log.txt", f.name)):
        hits, last = [], collections.deque(maxlen=10)
        with f.open(encoding="utf-8", errors="replace", newline=None) as fh:          # a progress bar's \r ends a line too
            if not want and f.stat().st_size > 200_000:
                fh.seek(f.stat().st_size - 200_000)
                fh.readline()
            for ln in (x.rstrip() for x in fh):
                if ln.strip() and not re.match(r"(?:QUEUED \S+|START|EXIT -?\d+) \d+$", ln):
                    last.append(ln)
                    if want and re.search(want, ln):
                        hits.append(ln)
        if hits:
            print(f"{f.name}, lines with /{want}/:\n" + "\n".join(hits))
        if last and (bad or not hits):
            print(f"{f.name}, its last lines:\n" + "\n".join(x if len(x) <= 600 else x[:600] + " [the line goes on in the log]" for x in list(last)[-10 if bad else -3:]))
    return 0


def run(e: str, gpus: int, hours: float, note: str, cmd: list, on: str = "", elsewhere: str = "", read: str = "") -> int:
    d = exp(e)
    try:
        re.compile(read)
    except re.error as x:
        return die(f"lab.py run --read: no regular expression ({x})")
    if not cmd:
        return die("lab.py run: give the command after --")
    held = sorted({x.strip() for x in on.split(",") if x.strip()})   # --on host:gpu,...: owned for the whole run, not read from a gap
    line = cmd[0] if len(cmd) == 1 else shlex.join(cmd)        # one word = a shell line; several = argv, kept word for word
    import gpus as cards
    any_ = held[0] if len(held) == 1 and ":" not in held[0] else ""      # --on host: the first card that comes free there
    if any_:
        if any_ not in [s["host"] for s in cards.servers()[0]]:
            return die(f"lab.py run --on {any_}: not a server of the `First GPUs:` lines of process/sites.md; or name the card, <host>:<gpu>")
        if "{gpu}" not in line and "KIT_GPU" not in says(line):
            return die(f"lab.py run --on {any_}: the card is known only when it starts: write {{gpu}} in the command where its number goes (e.g. `ssh {any_} docker exec -e CUDA_VISIBLE_DEVICES={{gpu}} ...`), "
                       "or let the script it starts read $KIT_GPU")
    elif any(not re.fullmatch(r"[\w.-]+:\d+", x) for x in held):
        return die("lab.py run --on: <host>:<gpu>[,<host>:<gpu>...], e.g. gs11:0,gs11:1, or <host> alone for any one card of it")
    named = "" if any_ or len({x.split(":")[0] for x in held}) != 1 else ",".join(sorted((x.split(":")[1] for x in held), key=int))     # the cards' numbers, known now
    if held and not any_ and not named and "{gpu}" in line:
        return die("lab.py run: {gpu} stands for card numbers of one server, and --on names several: write the numbers in the command")
    if held and gpus != len(held):
        return die(f"lab.py run: --gpus {gpus} but --on names {len(held)} GPU(s); give the same count")
    import hourly
    import partner
    for m, left, need in hourly.room() if gpus else []:       # a run on a server of ours (--on) writes to that server's disks: another disk counts only when it is named (tcq_sens 12-31)
        if left < need and (not held or f"{Path.cwd().resolve()}/".startswith(m.rstrip("/") + "/") or re.search(re.escape(m.rstrip("/")) + r"(?![\w.-])", says(line))):
            return die(f"{e}: {left:.0f} GB of your quota is left on {m}, under the {need:g} GB a run must find (`quota -s`): the outputs of the runs already open would "
                       f"fill it and all would be lost. Free some first: builds no running or planned step reads, of this and other investigations, after scripts/unused.py; that is yours to decide, not the user's")
    if gpus and (why := prior_gate(d) or decide_gate(d)):
        return die(why)
    if gpus:
        partner.begin(d)
        if o := owed(d):
            print(f"{e} still owes (is one of these to come before this run? `lab.py owe {e} --done N \"<result>\"` | `--drop N \"<evidence>\"`):\n" + "\n".join(o), file=sys.stderr)
    if gpus and used(d) + gpus * hours > budget_of(d) + 1e-9:
        return die(f"{e}: {round(used(d), 2):g} GPU-h reserved of {budget_of(d):g}; this run adds {gpus * hours:g}. Raise it with "
                   f"`lab.py budget {e} <GPU-h>`: the hours are yours to set (a notebook line says why), only a limit the user put in words holds a run back")
    why, seen = first_gpus(gpus, elsewhere) if gpus and not held else ("", "")
    if why:
        return die(f"{e}: {why}")
    k = 1 + max([int(m.group(1)) for r in runs(d) if (m := re.search(r"-r(\d+)$", r))] or [0])
    (d / "runs").mkdir(parents=True, exist_ok=True)
    while True:                                               # the folder is the claim: two launches at once never share a number
        try:
            (to := d / "runs" / f"r{k}").mkdir()
            break
        except FileExistsError:
            k += 1
    rid = f"{e}-r{k}"
    at, rev = ("", "") if held else (code_at(), code_rev(d, line))     # a queued run: taken when it starts (snap), the code may change before
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    (to / "cmd.txt").write_text(line + "\n")
    logf = to / "log.txt"
    rec = shlex.join([sys.executable, str(Path(__file__).resolve().with_name("watch.py")), "--reconcile"])
    me = shlex.join([sys.executable, str(Path(__file__).resolve())])
    cards.LOCKS.mkdir(parents=True, exist_ok=True)
    off = f'{{ echo "CANCELLED $(date +%s)"; {rec} > /dev/null 2>&1; exit 75; }}'     # its wait was stopped: it never starts (subset 12-25: it did, beside its replacement)
    wait = "".join(f'exec {9 + i}>{shlex.quote(str(cards.LOCKS / x.replace(":", "_")))}.lock; flock {9 + i} || {off}; ' for i, x in enumerate(held))
    if any_:
        g = shlex.join([sys.executable, str(HERE / "gpus.py")])
        wait = (f'while :; do KIT_GPU=$({g} pick {any_} $$) || {off}; exec 9>{shlex.quote(str(cards.LOCKS))}/{any_}_$KIT_GPU.lock; flock -n 9 && break; sleep 1; done; '
                f'{g} leave {any_} $$; export KIT_GPU; ')
    if named:
        wait += f"export KIT_GPU={named}; "
    wait = (f'echo "QUEUED {",".join(held)} $(date +%s)"; ' + wait) if held else ""
    do = f'L=$(< {shlex.quote(str(to / "cmd.txt"))}); bash -c "${{L//\\{{gpu\\}}/$KIT_GPU}}"' if any_ or (named and "{gpu}" in line) else f"(\n{line}\n)"
    body = f"if {me} snap {e} {rid}{f' {any_}:$KIT_GPU' if any_ else ''}; then\n{do}; rc=$?; else rc=97; fi" if held else f"(\n{line}\n); rc=$?"     # its own shell: a `cd` or `exit` in it is not the wrapper's
    shut = "".join(f" {9 + i}>&-" for i in range(1 if any_ else len(held)))                               # the cards' locks are the run's alone
    see = f"( {me} where {e} {rid} --beside $$ > /dev/null 2>&1{shut} & ); " if held or shutil.which("sbatch") else ""     # not a child: a `wait` in the command never waits for it
    sh = (f'{wait}echo "START $(date +%s)"; {see}{body}; {me} where {e} {rid} $rc 2> /dev/null || echo "EXIT $rc $(date +%s)"; '
          f'{rec} > /dev/null 2>&1; {me} partner {e} > /dev/null 2>&1; exit $rc')   # where: the Slurm jobs it submitted are waited for; only then the EXIT stamp and the end row
    row = {"run_id": rid, "exp": e, "event": "launch", "launched": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "host": socket.gethostname().split(".")[0], "gpus": gpus, "hours": hours, **({"on": held} if held else {}), **({"first_gpus": seen} if seen else {}), "log": str(logf), "cmd": line,
           "code_rev": rev, **({"code_at": at} if at else {}), "git": head, "status": "running", "note": note, **({"read": read} if read else {}),
           "eta": time.strftime("%Y-%m-%dT%H:%M", time.localtime(time.time() + hours * 3600))}
    add(d / "jobs.jsonl", row)                         # recorded before it starts: a fast run's end row never precedes its launch
    with logf.open("a") as out:
        p = subprocess.Popen(["bash", "-c", sh], stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True,
                             env={**os.environ, **job_env(to)})
    add(d / "jobs.jsonl", {"run_id": rid, "event": "started", "pid": p.pid})
    keep({"path": str(to), "for": f"{e} evidence until it closes", "until": "close", "added": now()})
    t = track_of(e)
    for h in {x.split(":")[0] for x in held}:
        news(drop=f"IDLE GPUs {h}:")
    news(drop=f"IDLE [track {t}]" if t else "IDLE since")     # something runs again
    log(e, f"run {rid} started ({gpus} GPU x {hours:g} h, code {rev or 'taken when it starts'}){': ' + note if note else ''}{f' [{seen}]' if seen else ''}")
    tell_partner(e)
    if seen:
        print(f"first GPUs: {seen}")
    if gpus and not read and "read.txt" not in says(line):
        print("no --read \"<regex>\" (the log lines with the numbers the plan predicts): its ENDED line will bring only the log's last three lines")
    print(f"{rid} started: pid {p.pid}; log {logf} (an sbatch command: it ends when its Slurm job ends)"
          + (f"; it starts when {f'a card of {any_} is free, in its turn' if any_ else ', '.join(held) + (' are' if len(held) > 1 else ' is') + ' free of other `--on` runs'} (QUEUED / START in the log); to withdraw it before that: kill -- -{p.pid}" if held else ""))
    return 0


def where(e: str, rid: str, rc: int | None, pid: int = 0) -> int:
    """The Slurm jobs of a run, looked at once a minute from its start (watch.see_jobs writes each down while Slurm knows it). `pid`: beside
    the command, while its wrapper lives (both also say when a job's GPUs do nothing for an hour: watch.gpu_idle; how much the cards of our own servers work is
    written down here too: watch.cards_work); `rc`: after the command, until its last job has ended. 1 when there was none: the wrapper
    stamps its own EXIT. The end row (status, GPU hours) is made from these jobs by watch.py --reconcile alone."""
    import watch
    r, gap = exp(e) / "runs" / rid.rsplit("-", 1)[1], float(os.environ.get("KIT_SLURM_POLL", 60))
    if pid:
        seen = time.time()
        while Path(f"/proc/{pid}").exists() and not (r / "returned").exists():
            t = time.time() + gap
            seen = watch.cards_work(r, runs(exp(e)).get(rid, {}).get("on"), seen)
            for ln in watch.gpu_idle(r, watch.see_jobs(r), rid):
                news(ln)
            gpu_loss(e)
            while time.time() < t and Path(f"/proc/{pid}").exists() and not (r / "returned").exists():
                time.sleep(min(2, gap))
        return 0
    import partner
    partner.meet(exp(e))                                                    # before its end row
    (r / "returned").write_text(f"{rc}\n")                                  # the watcher beside the command ends; this one goes on
    kids = watch.see_jobs(r)
    add(exp(e) / "jobs.jsonl", {"run_id": rid, "event": "where", "where": "slurm" if kids else "local"})
    if not kids:
        return 1
    while not watch.jobs_over(kids):
        for ln in watch.gpu_idle(r, kids, rid):
            news(ln)
        gpu_loss(e)
        time.sleep(gap)
        kids = watch.see_jobs(r)
    news(drop=f"GPU IDLE {rid} ")
    if subprocess.run([sys.executable, str(HERE / "slurm/disk.py"), "wait", *kids], capture_output=True, env={**os.environ, "KIT_ROOT": str(Path.cwd())}).returncode:     # the outputs are here before the run is told as ended
        print("kit: outputs of these jobs are not here after half an hour; tried further, `python3 scripts/slurm/disk.py ensure` says why")
    print("Slurm " + " ".join(f"{j}={'GONE (its end was not seen)' if k.get('gone') else k['state']}" for j, k in kids.items()) + f"\nEXIT {rc} {int(time.time())}", flush=True)
    return 0


def snap(e: str, rid: str, on: str = "") -> int:
    """The code snapshot of a queued run (`--on`), taken by its wrapper once it holds its GPUs: the record is what runs (12-22)."""
    d = exp(e)
    at = code_at()                                            # before code_rev: an edit made while it waits for its turn is in both
    add(d / "jobs.jsonl", {"run_id": rid, "event": "snapshot", **({"on": [on]} if on else {}), "code_rev": code_rev(d, (d / "runs" / rid.rsplit("-", 1)[1] / "cmd.txt").read_text()),
                             **({"code_at": at} if at else {})})
    tell_partner(e)
    return 0


def result(e: str, text: str, rk: str) -> int:
    import partner
    d = exp(e)
    partner.meet(d)
    add(d / "results.jsonl", {"t": now(), "run": rk, "result": text.strip()})
    log(e, f"result{' ' + rk if rk else ''}: {text}")
    tell_partner(e)
    return 0


def pending(d: Path) -> list:
    """What a closed investigation still waits for: the partner's closing turn, running or differing. Read from its records every time."""
    if d.name not in closed_exps():
        return []
    import partner
    v = partner.settled(d)
    return [] if not v else [("partner", v)] if v == "running" else [(v, "differs")]


def learned(e: str) -> str:
    """What an investigation learned: its latest outcomes row (the last word may amend the closing one)."""
    rows = [o for o in jsonl(Path("knowledge/outcomes.jsonl")) if o.get("exp") == e and o.get("kind") == "lab" and o.get("learned")]
    return rows[-1]["learned"] if rows else ""


def closed_exps() -> set:
    """Investigations with a closing outcomes row (an amendment is not a close)."""
    return {o.get("exp") for o in jsonl(Path("knowledge/outcomes.jsonl")) if not o.get("amends")}


def owed_checks() -> list:
    """[(E, pN, "differs")] over the closed investigations: the act lines of the hourly check (CHECK ...)."""
    return [(d.name, c, v) for d in sorted(Path("experiments").glob("E-*")) for c, v in pending(d) if v != "running"]


def alive(pid: str) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"     # a zombie has ended
    except (OSError, IndexError):
        return False


def ideas_done(d: Path):
    """The newest ideas round with every call ended and at least one real answer (an empty, failed or running round is none, nor is the problem author alone)."""
    live = Path("process/calls_running.txt").read_text(errors="replace") if Path("process/calls_running.txt").is_file() else ""
    for r in sorted((d / "ideas").glob("i*"), key=lambda x: int(x.name[1:]) if x.name[1:].isdigit() else 0, reverse=True):
        tag = f"lab-ideas-{d.name}-{r.name}-"
        running = [ln for ln in live.splitlines() if tag in ln and (k := ln.split()[0].split("@")[0]).isdigit() and alive(k)]
        if not running and any(a.stat().st_size > 200 for a in r.glob("*/answer.md") if a.parent.name != "problem"):
            return r
    return None


def keep(row: dict | None = None, d: Path | None = None) -> None:
    """process/keep.jsonl: add a row, or release those of an investigation; one at a time (a launch during a rewrite lost its row)."""
    import fcntl
    k = Path("process/keep.jsonl")
    with open("process/keep.lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if row:
            add(k, row)
        elif k.exists():
            rows = jsonl(k)
            for r in rows:
                if str(r.get("path", "")).startswith(str(d) + "/") and "released" not in r:
                    r["released"] = f"{now()}, {d.name} closed"
            tmp = k.with_name(f"keep.jsonl.tmp{os.getpid()}")
            tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
            os.replace(tmp, k)


def release(d: Path, e: str) -> None:
    keep(d=d)


def close(e: str, text: str) -> int:
    """Closes at once (nothing waits); while the partner rebuilds the conclusion it is provisional and the evidence kept."""
    import partner
    d = exp(e)
    if e in closed_exps() and partner.turns(d):          # said once more, after the partner's closing turn: the last word
        n = partner.settled(d)
        if n == "running":                               # the turn reads the first sentence: another one now would pass unread
            return die(f"{e}: the partner is still rebuilding the closing sentence from the records; when it ends, a CHECK line comes if it differs")
        add(Path("knowledge/outcomes.jsonl"), {"exp": e, "date": now(), "kind": "lab", "learned": text.strip(), "amends": n or "close"})
        log(e, f"closing sentence, last word{f' after {n}' if n else ''}: {text}")
        if n:
            f = d / "partner" / f"{n}.json"
            f.write_text(json.dumps({**json.loads(f.read_text()), "answered": now()}) + "\n")
            news(drop=f"CHECK {e} ")
            release(d, e)
        return 0
    if e not in closed_exps() and (o := owed(d)):
        return die(f"{e} still owes; each is done, dropped with the evidence, or moved to the investigation it bears on before it closes: `lab.py owe {e} --done N \"<result>\"` | `--drop N \"<evidence>\"` | `--move N E-MMMM`\n" + "\n".join(o))
    if e not in closed_exps() and not partner.turns(d):
        partner.join(d)                                  # never followed (no GPU run, or idle since before the partner): its close still is
    add(Path("knowledge/outcomes.jsonl"), {"exp": e, "date": now(), "kind": "lab", "learned": text.strip()})
    p = pending(d)
    if not p:
        release(d, e)
    log(e, f"closed: {text}" + (f" (provisional until answered: {', '.join(f'{c} {v}' for c, v in p)})" if p else ""))
    tell_partner(e)
    import hourly
    if g := hourly.going(e):
        print(f"{e} closed. Its storage is temporary and goes in a day{'' if e in hourly.temporary() else ' (of this one, opened before that rule, only files of 50 MB and more)'}; move what a claim or a later test needs into its keep/ (or experiments/{e}/) now:\n" + "\n".join(g))
    return 0


FIRST = 8                  # open lines of a plan the Resume gives whole
REST_H = 48.0              # an investigation without a run or an entry for so long is one line in the Resume


def status(resume: bool = False, of: str = "") -> int:
    """of (the Resume): the tracks of this session, comma-separated, or "lead" (what no track has); the others' investigations are one line each. Empty: all."""
    import partner
    closed = closed_exps()
    shown = 0
    if questions():
        ask()
    for d in sorted(Path("experiments").glob("E-*")):
        if not (d / "log.md").is_file() or d.name in closed:
            continue
        t = (d / "log.md").read_text(errors="replace")
        q = re.search(r"^- Question: (.*)", t, re.M)
        age = (time.time() - (d / "log.md").stat().st_mtime) / 3600
        rs = runs(d)
        live = [r for r, x in rs.items() if run_state(x)[0] == "live"]
        cs = [f"{x['n']} {x['kind']}{' FAILED' if x.get('failed') else ' differs' if x['tell'] and x['kind'] == 'close' else ''}" for x in partner.turns(d)[-4:] if x['kind'] != 'join']
        tr = track_of(d.name)
        shown += 1
        other = bool(of) and (tr or "lead") not in of.split(",")
        if resume and (other or not live and age > REST_H and not owed(d)):
            print(f"{d.name}{f' [track {tr}]' if tr else ''}, {'another session has it' if other else f'at rest for {age / 24:.0f} days'}: {q.group(1) if q else '?'} ({d}: log.md, plan.md, results.jsonl)")
            continue
        print(f"{d.name}{f' [track {tr}]' if tr else ''}: {q.group(1) if q else '?'}\n  GPU-h {round(used(d), 2):g} of {budget_of(d):g}; last entry {age:.1f} h ago; "
              f"runs {len(rs)} ({len(live)} open: {' '.join(live) or '-'}); results {len(jsonl(d / 'results.jsonl'))}; "
              f"partner: {'; '.join(cs) or '-'}")
        if resume:                                     # after a compaction: what is decided and undecided now, what is owed, and where the researcher stood; what is over is named by its place
            if x := next((x for x in reversed(jsonl(d / "decided.jsonl")) if x.get("round", "") is not None), None):
                print(f"  Decided last ({x.get('t')}, {x.get('round') or 'the user'}): {partner.decision(x)}")
            stand, over = partner.plan_lines((d / "plan.md").read_text(errors="replace") if (d / "plan.md").is_file() else "")
            print("  Open decisions (plan.md" + (f"; {len(over)} settled or dropped lines only there" if over else "") + "):" + ("\n" + "\n".join(f"  {ln}" for x in stand[:FIRST] for ln in x.splitlines()) if stand else " none stands, or no such section yet"))
            if stand[FIRST:]:                          # the plan has what comes next first
                print(f"  {len(stand) - FIRST} further open lines, by their question only (whole: {d}/plan.md):\n" + "\n".join("  . " + " ".join(x.lstrip("-*| ").split("|")[0].split()) for x in stand[FIRST:]))
            if o := owed(d):
                print("  Owed: taken and not done yet (`lab.py owe`):\n" + "\n".join(f"  {x}" for x in o))
            last = [x for x in t.split("## Notebook", 1)[-1].splitlines() if x.startswith("- ")][-4:]
            print("\n".join(f"  {ln}" for ln in last))
            if res := [x for x in jsonl(d / "results.jsonl")[-5:] if str(x.get("result")) not in "\n".join(last)]:
                print("  Last results beside these (all: results.jsonl):\n" + "\n".join(f"  * {x.get('t')} {x.get('run') or ''} {x.get('result')}" for x in res))
    if not shown:
        print("no open investigation: `lab.py new \"<question>\" --goal \"<charter sentence>\" --budget <GPU-h>`")
    for e, c, v in owed_checks():
        if e in closed:
            print(f"{e} (closed, provisional): {partner.act(e, c)}")
    return 0


ANGLES = ("decision", "design", "outside")


GEMINI_ROLES = ("idea_author", "review")      # what the user has it for (01-02, after the stop of 01-01): proposals (`ideas`, `decide`) and the project review; "partner" is not among them


def gemini_off(role: str, floor: int = 1, pace: float = 0) -> str:
    """'' when Gemini takes this role (idea_author, review), else why not: turned off in kit.json, not installed, or less than `floor` % of its weekly
    quota left (pace: or less than `pace` % for each day until it is full again). On by default (user 12-26); kit.json {"gemini": {"on": false}} turns it off. A block without "on" is of the old form and says nothing."""
    if x := gemini_stopped(role):
        return x
    try:
        cfg = json.loads(Path("kit.json").read_text()).get("gemini") or {}
    except (OSError, ValueError, AttributeError):
        cfg = {}
    if isinstance(cfg, dict) and "on" in cfg and (cfg["on"] is not True or (cfg.get("roles") is not None and role not in cfg["roles"])):
        return "Gemini is off in kit.json"
    g = os.environ.get("GEMINI") or shutil.which("agy") or str(Path.home() / ".gemini/bin/agy")
    try:
        r = subprocess.run([g, "usage"], capture_output=True, text=True, timeout=25, stdin=subprocess.DEVNULL,
                           env={"SSH_CONNECTION": "cron", **os.environ})       # agy reads its login file only in an ssh session, else a desktop keyring: from cron it was "not signed in" (12-26)
    except (OSError, subprocess.TimeoutExpired):
        return "agy not reachable"
    if r.returncode:
        return "agy does not answer (not logged in?)"
    left = {k: int(v) for k, v in re.findall(r"^Gemini Models\t(Weekly|Five Hour) Limit Remaining\t(\d+)%", r.stdout, re.M)}
    if pace and (m := re.search(r"^Gemini Models\tWeekly Limit Remaining\t\d+%\t(\S+)Z", r.stdout, re.M)):
        try:
            floor = max(floor, pace * (calendar.timegm(time.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S")) - time.time()) / 86400)
        except ValueError:
            pass
    if left.get("Weekly", 100) < floor or left.get("Five Hour", 100) < 1:
        return f"Gemini's quota left: {left} % (needs {floor:.0f} % of the week)"
    return ""                                           # unknown: the call itself is skipped when capped


def gemini_stopped(role: str) -> str:
    """Why the user has no Gemini call made for this role in any project, or ''."""
    return "" if role in GEMINI_ROLES or "KIT_GEMINI_ALL" in os.environ else f"the user stopped Gemini for all but {' and '.join(GEMINI_ROLES)} (01-01, 01-02)"


def angle_text(a: str) -> str:
    """One angle of prompts/idea_angles.md, with its common part."""
    f = KIT / "prompts" / "idea_angles.md"
    part = dict(re.findall(r"^## (\w+)\n(.*?)(?=^## |\Z)", f.read_text(), re.M | re.S)) if f.is_file() else {}
    return "\n".join(part.get(k, "").strip() + "\n" for k in (a, "all"))


def packet(p: Path, e: str, prompt: str, asks: str = "", facts: str = "", free: bool = False) -> None:
    """What an author gets: frozen copies of the user's words, the charter, the facts, what was tried and the papers on file nearest to them, whole;
    the notebook never (Codex review 12-21: it anchors them on the researcher's favourite)."""
    d = exp(e)
    q, g = asked(d)
    res = (d / "results.jsonl").read_text(errors="replace") if (d / "results.jsonl").is_file() else "(none yet)\n"
    known = []
    for x in sorted(closed_exps()):
        t, p_ = learned(x), pending(Path("experiments") / x) if (Path("experiments") / x).is_dir() else []
        if t:
            known.append(f"- {x}: {t}" + (f" (provisional: {', '.join(f'{c} {v}' for c, v in p_)})" if p_ else "") + "\n")
    p.mkdir(parents=True)
    problem = free or p.name == "problem"                     # gets the goal without the question or the facts (user 12-23): an author of its own,
    #                                                           since the three angles need the measured failure (E-0190 came from it)
    #                                                           `free`: both authors of a course, with the results too and nothing else of the researcher's (01-02)
    if problem:
        (p / "goal.md").write_text(f"Goal sentence: {g}\n")
        if free:
            (p / "results.jsonl").write_text(res)
    elif asks:
        (p / "question.md").write_text(f"# Asked ({now()})\n\n{asks}\n\nInvestigation {e}: {q}\nGoal sentence: {g}\n")
        (p / "results.jsonl").write_text(res)
    else:
        (p / "question.md").write_text(f"# {e}\n\nQuestion: {q}\nGoal sentence: {g}\n\n## Scored results\n{res}")
    for src, dst in (("CHARTER.md", "CHARTER.md"), ("process/goal_sources.md", "user_words.md"), (f"{d}/facts.md", "facts.md")):
        if Path(src).is_file() and not (problem and dst == "facts.md"):
            (p / dst).write_text(Path(src).read_text(errors="replace"))
        if facts and not problem and dst == "facts.md":
            with (p / dst).open("a") as f:                    # what the question is about, beside the investigation's own
                f.write(f"\n\n# Facts given with the question ({now()})\n\n{facts}\n")
    if free:
        near(f"{g} {re.split(r'(?m)^## 2', (p / 'CHARTER.md').read_text(errors='replace'))[0] if (p / 'CHARTER.md').is_file() else ''}", p / "near.md")
    elif not problem:                                         # (12-29: two authors of a hand-written round offered a published method as new; it was on file)
        near(f"{q} {asks} {(p / 'facts.md').read_text(errors='replace') if (p / 'facts.md').is_file() else ''}", p / "near.md")
    (p / "root.txt").write_text(str(Path.cwd().resolve()) + "\n")
    (p / "gap.md").write_text((KIT / "prompts" / "gap.md").read_text())
    subprocess.run([sys.executable, str(HERE / "tried.py"), str(p), e], capture_output=True, timeout=120)   # failed / rejected / untested, nearest first
    tf = p / "tried.md"
    tf.write_text((tf.read_text(errors="replace") if tf.is_file() else "") + "\n## Closed lab investigations (what they learned)\n" + ("".join(known) or "(none)\n"))
    (p / "PROMPT.md").write_text(prompt)


NAMES = {"codex": "Codex astra", "claude": "Claude Opus", "fable": "Claude Fable", "gemini": "Gemini Neon"}


def author(p: Path, e: str, k: str, m: str) -> None:
    """One read-only call of model m on the packet p."""
    d = p.resolve()
    cl = f'cl "{d}" "{d / "answer.md"}" "{d / "answer.json"}"'
    call = {"codex": f'cx "{d}" "{d / "answer.md"}" "{d / "answer.jsonl"}"', "claude": f'CL_ROOT="$PWD" {cl}', "fable": f'CL_ROOT="$PWD" CL_MODEL=fable {cl}',
            "gemini": f'CL_ROOT="$PWD" gm "{d}" "{d / "answer.md"}" "{d / "answer.json"}" idea_author || CL_ROOT="$PWD" CL_MODEL=fable {cl}'}[m]
    start(["bash", "-c", f"source scripts/kit.sh; {call}"], p, "ideas", e, k)


def ideas(e: str, only: str = "", asks: str = "", judge: str = "", facts: str = "", mine_: str = "", why: str = "") -> int:
    """Blind authors, each in its own call on a frozen packet: Codex astra, Claude Opus and a third (Gemini Neon, or where it is off, absent or out
    of quota Claude Fable; while the user has Gemini stopped a judging goes to the first two alone: a second Claude is no outside view). Three forms: one angle each (prompts/idea_angles.md; user 12-21: all three by default, one when the researcher picks it;
    the models rotate over them with each full call, process/lab_ideas_turn); `asks`: the course of the investigation, two authors without anything
    of the researcher's (`lab.py decide`, user 01-02; why: what started it); `judge` iN: each judges all the answers of that round, unnamed. A round is a folder iN whatever its form, so one
    end line and one reader serve all three. Input only: nothing selects or votes."""
    d = exp(e)
    if only and only not in (*ANGLES, "problem"):
        return die(f"--angle: one of {', '.join(ANGLES)}, problem")
    if bool(only) + bool(asks) + bool(judge) > 1:
        return die("one of --angle, --judge")
    if (facts or mine_) and not (asks or judge):
        return die("--facts and --mine (your own answer) go with --judge")
    for f in (facts, mine_):
        if f and not Path(f).is_file():
            return die(f"no file {f}")
    extra, old, texts = Path(facts).read_text(errors="replace") if facts else "", d / "ideas" / judge, []
    if judge:
        mine_ = mine_ or (str(old / "mine.md") if (old / "mine.md").is_file() else "")
        texts = [x.read_text(errors="replace").strip() for x in [*sorted(old.glob("*/answer.md")), *([Path(mine_)] if mine_ else [])] if x.stat().st_size > (0 if x == Path(mine_) else 200)] if re.fullmatch(r"i\d+", judge) else []
        if len(texts) < 2:
            return die(f"--judge {judge}: two answers or more are needed, ideas/{judge}/ has {len(texts)}")
        texts.sort(key=lambda x: hashlib.sha256(x.encode()).hexdigest())       # an order that names nobody
        asks = (old / "asked.md").read_text(errors="replace").strip() if (old / "asked.md").is_file() and not (old / "course").is_file() else asked(d)[0]
    third = "fable" if gemini_off("idea_author") else "gemini"
    models = ("codex", "claude", third)
    n = 1 + max([int(x.name[1:]) for x in (d / "ideas").glob("i*") if x.name[1:].isdigit()] or [0])
    base = d / "ideas" / f"i{n}"
    if asks:
        pick = {m: m for m in (models if judge else ("codex", "claude" if third == "fable" else third)) if m != "fable"}
        text = (KIT / "prompts" / ("lab_judge.md" if judge else "lab_course.md")).read_text()
        prompt = lambda a: text
        base.mkdir(parents=True)
        (base / "asked.md").write_text(asks + "\n")
        if not judge:                                         # given the researcher's question, facts or past decisions, all agree with what these take as settled (01-01, 01-02)
            (base / "course").write_text((why or "the researcher asked") + "\n")
            (d / "partner" / "course").unlink(missing_ok=True)
    else:
        turn_f = Path("process/lab_ideas_turn")
        turn = int(turn_f.read_text().strip() or 0) if turn_f.is_file() else 0
        pick = {ANGLES[(turn + k) % 3]: m for k, m in enumerate(models)} | {"problem": "codex"}       # model k takes angle (turn + k) % 3
        full = any(len(list(i.glob("*/PROMPT.md"))) >= len(ANGLES) and not (i / "asked.md").is_file() for i in (d / "ideas").glob("i*"))
        pick = {a: pick[a] for a in ([only] if only else ANGLES if full else (*ANGLES, "problem"))}
        prompt = lambda a: (KIT / "prompts" / "lab_problem.md").read_text() if a == "problem" else (KIT / "prompts" / "lab_ideas.md").read_text().replace("@ANGLE@", angle_text(a))
        if not only:
            turn_f.write_text(f"{turn + 1}\n")
    for i, a in enumerate(pick):                              # every packet before the first call: a round ends when all its folders have
        packet(base / a, e, prompt(a), asks, extra, bool(asks) and not judge)
        if judge:                                             # each starts at another one: the first read weighs most
            (base / a / "proposals.md").write_text("".join(f"# Proposal {chr(65 + (i + j) % len(texts))}\n\n{texts[(i + j) % len(texts)]}\n\n\n" for j in range(len(texts))))
    for a, m in pick.items():
        author(base / a, e, f"i{n}/{a}", m)
    who = ", ".join(NAMES[m] if asks else f"{a}={NAMES[m]}" for a, m in pick.items())
    log(e, f"ideas i{n} started, {f'each judging the {len(texts)} answers of {judge}' if judge else 'blind'}, input only: {who} -> {base}/{'<model>' if asks else '<angle>'}/answer.md; "
           + (f"on the course ({why or 'asked by hand'}); " if asks and not judge else "") + "note what you take, set aside and why")
    print(f"ideas i{n}: {who}; answers in {base}/*/answer.md (input only: you decide)" + (f"; 5 to 9 minutes, an ENDED line tells you; then `lab.py decide {e} i{n} --take ... --method ...`" if asks and not judge else ""))
    return 0


COURSE = "What does this investigation rest on, what do its results mean for that, and which line of work follows?"
COURSE_H, TURN_H = 12.0, 3.0      # a course lasts half a day of new results; a word of the user on the direction, or the partner's, starts another one this long after the last


def rounds(d: Path) -> list:
    """The rounds of `lab.py decide` of an investigation, oldest first."""
    return sorted((x for x in (d / "ideas").glob("i*") if x.name[1:].isdigit() and is_round(x)), key=lambda x: int(x.name[1:]))


def ask_all(e: str, why: str = "") -> int:
    """`lab.py decide`: the course of an investigation, from two models that get the user's words and the results and nothing of the researcher's (user 01-02: in 99 rounds of three days the others answered inside what the
    researcher had already taken as settled; a limit it had set by hand stood as "the rule" through six of them until the user threw it out; asked this way, two of two named it a day earlier; work/0102-course)."""
    import fcntl
    d = exp(e)
    with (d / "course.lock").open("a") as lk:                # the hourly check, the partner and the researcher may come at once
        fcntl.flock(lk, fcntl.LOCK_EX)
        last = (rounds(d) or [None])[-1]
        if last and "still runs" in round_state(last):
            return die(f"{e}: {round_state(last)}; an ENDED line tells you")
        if why_ := open_round(d):
            return die(f"{e}: {why_}")
        return ideas(e, asks=COURSE, why=why)


def open_round(d: Path) -> str:
    """Why the last course waits for the researcher ('' when none does)."""
    last = (rounds(d) or [None])[-1]
    if not last or not (last / "course").is_file() or last.name in [x.get(k) for x in jsonl(d / "decided.jsonl") for k in ("round", "over")] or round_state(last) or not answers(last):
        return ""
    return (f"the answers on the course are there and not decided on: read ideas/{last.name}/*/answer.md whole, then `lab.py decide {d.name} {last.name} --take \"<from each answer, what you took and declined, with the evidence>\" "
            f"--method \"<sentence>\"|none`")


def directions(since: float) -> list:
    """The user's words on the direction written down after `since` (process/goal_sources.md: `- <date time> ... [for: ...; direction]`)."""
    f, out = Path("process/goal_sources.md"), []
    for ln in f.read_text(errors="replace").splitlines() if f.is_file() else []:
        m = re.match(r"- (?:\([^)]*\) )?(\d{4}-\d\d-\d\d \d\d:\d)([\dx])", ln)
        if m and re.search(r"\bdirection\b[^\[\]]*\]", ln):
            try:
                if time.mktime(time.strptime(m[1] + m[2].replace("x", "9"), "%Y-%m-%d %H:%M")) > since:
                    out.append(ln)
            except ValueError:
                pass
    return out


def course_due(d: Path) -> str:
    """Why another course is asked for now, without the researcher having to think of it ('' = not): the partner says the work is off its course (its `course:` line, kept in partner/course until a round starts), the user said something on the direction, or results came in and the last is
    COURSE_H old. Never while one runs or waits for the researcher, nor TURN_H after the last; an investigation at rest is left alone."""
    import partner
    rs, res = rounds(d), jsonl(d / "results.jsonl")
    if partner.OFF or not partner.ran(d) or not res or open_round(d) or rs and "still runs" in round_state(rs[-1]):
        return ""
    off = f.read_text().strip() if (f := d / "partner" / "course").is_file() else ""
    at = (rs[-1] / "asked.md").stat().st_mtime if rs else 0
    stamp = lambda s: time.strftime("%Y-%m-%d %H:%M", time.localtime(s))
    if time.time() - at < TURN_H * 3600 or max(str(x.get("t") or "") for x in res) < stamp(time.time() - 24 * 3600):
        return ""
    if off:
        return f"the partner: {off}"
    if at and directions(at):
        return "the user said something on the direction since the last one"
    return f"new results, {COURSE_H:g} h after the last one" if time.time() - at >= COURSE_H * 3600 and any(str(x.get("t") or "") > stamp(at) for x in res) else ""


def owed(d: Path) -> list:
    """What was taken from a review, a partner's answer, a round or the user and is neither done nor dropped (owed.jsonl), oldest first, one line each."""
    rows = jsonl(d / "owed.jsonl")
    over_ = {n for r in rows for n in r.get("over", [])}
    return [f"- {r['n']} ({r['t']}, from {r['from']}): {r['what']}" for r in rows if r.get("what") and r["n"] not in over_]


def owe(e: str, what: str = "", source: str = "", over_: str = "", how: str = "", done: str = "done") -> int:
    """`lab.py owe`: a thing taken is a row until its result or the evidence against it is written (12-30: a control taken from the partner on 12-29 was never run; 5.9 GPU-h later the review
    asked for it again. "TAKEN" stood in the notebook, which the other models do not read, and the partner does not repeat what was taken)."""
    d = exp(e)
    f, rows = d / "owed.jsonl", jsonl(d / "owed.jsonl")
    if over_:
        ns = [int(x) for x in re.findall(r"\d+", over_)]
        bad = set(ns) - {int(x.split()[1]) for x in owed(d)}
        to = how.strip()
        if done == "moved" and ns and not bad:
            if not re.fullmatch(r"E-\d+", to) or to == e or not (Path("experiments") / to / "log.md").is_file() or to in closed_exps():
                return die(f"lab.py owe {e} --move N[,N] <an open investigation>")
            for r in rows:
                if r.get("n") in ns:
                    owe(to, r["what"], f"{e} {r['from']}")
            how = f"to {to}"
        elif bad or not ns or len(how.split()) < 3:
            return die(f"lab.py owe {e} --done N[,N] \"<the result, with its number or run>\" | --drop N[,N] \"<the evidence that it is not needed>\"" + (f"; not open: {', '.join(map(str, sorted(bad)))}" if bad else ""))
        add(f, {"t": now(), "over": ns, done: " ".join(how.split())})
        log(e, f"owed {', '.join(map(str, ns))} {done}: {how}")
    elif what:
        if not source:
            return die(f'lab.py owe {e} "<what will be done, and before what>" --from "<pN | iN | review id D1 | the user, date>"')
        import fcntl
        with (d / "owed.lock").open("a") as lk:              # the number and its row as one
            fcntl.flock(lk, fcntl.LOCK_EX)
            n = 1 + max([r["n"] for r in jsonl(f) if r.get("n")], default=0)
            add(f, {"n": n, "t": now(), "from": source, "what": " ".join(what.split())})
        log(e, f"owed {n} (from {source}): {what}")
    else:
        print("\n".join(owed(d)) or f"{e} owes nothing")
    return 0


def is_round(r: Path) -> bool:
    return (r / "course").is_file() or (r / "mine.md").is_file() and (r / "asked.md").is_file()      # mine.md: a round of before 01-02


def round_state(r: Path) -> str:
    """"" when a round of `decide` can be decided on, else why not."""
    if not is_round(r):
        return f"ideas/{r.name} is no round of `lab.py decide`"
    open_ = [x for x in r.iterdir() if x.is_dir() and not (x / "ended").is_file()]
    if open_ and time.time() - max((r / "asked.md").stat().st_mtime, 0) < PRIOR_DEAD:
        return f"round {r.name} still runs: {', '.join(x.name for x in open_)}"
    if not answers(r):                                        # nobody said anything: asked once more, and never a lock
        had = [x for x in r.parent.glob("i*") if x != r and is_round(x)]
        last = max(had, key=lambda x: int(x.name[1:]), default=None)
        if last is None or answers(last) or time.time() - (last / "asked.md").stat().st_mtime > 6 * 3600:
            return f"round {r.name} brought no answer (the logs in ideas/{r.name}/*/ say why): ask once more; if that brings none either, you decide alone and say so"
    return ""


def answers(r: Path) -> list:
    return sorted(x.parent.name for x in r.glob("*/answer.md") if x.stat().st_size > 200)


def compare(e: str, m: str) -> str:
    """A method of the investigation's own is compared with published work, once: not when it was already here, or as a candidate whose comparison is over and decided. The kN it started, or ''."""
    if os.environ.get("KIT_NO_PRIOR"):
        return ""
    is_ = lambda k: same_method(head_of(k).partition(": ")[2]) == same_method(m)
    over_ = lambda k: (k / "ended").is_file() and len(v := verdicts(k)) == len(SEATS) and (set(v.values()) == {"GO"} or (k / "decision.md").is_file())
    if not any(is_(k) for k in prior_dirs(exp(e) / "prior")) and not any(is_(k) and over_(k) for k in prior_dirs(PRIOR_NEW)):
        prior(e, m)
        return next((k.name for k in reversed(prior_dirs(exp(e) / "prior")) if is_(k)), "")
    return ""


METHOD = ("--method: is what you chose a remedy, design or procedure of your own that others would use if it worked, new or changed since the last comparison? Then \"<one plain sentence: what it observes, "
          "what it decides or changes from that, in which kind of system; no project names or numbers>\", or kN when prior/kN of this investigation compares it already, in whoever's words. A measurement, a control, a cause to find, a published method rebuilt: --method none")


def said_method(m: str, e: str = "") -> str:
    """The --method as one line; '' when it says neither `none` nor a sentence. kN: the method that comparison of E is about, so that one begun from the partner's words is not bought again in
    the researcher's (01-01: twice in 12 h, once a minute apart; whether two sentences mean one method is the researcher's to say)."""
    m = " ".join((m or "").split())
    if e and re.fullmatch(r"k\d+", m):
        h = head_of(exp(e) / "prior" / m)
        if h.startswith("Method: "):
            print(f"prior/{m} compares: {h.partition(': ')[2]}", file=sys.stderr)         # a wrong number is seen at once
        return h.partition(": ")[2] if h.startswith("Method: ") else ""
    return "none" if m.lower() == "none" else m if len(m.split()) >= 6 else ""


def branch(e: str, method: str) -> int:
    """`lab.py decide E --method ...` alone: the design of the line became definite since its decision."""
    d, m = exp(e), said_method(method, e)
    rows = jsonl(d / "decided.jsonl")
    if not m:
        return die(METHOD)
    if not rows:
        return die(f"{e}: nothing is decided yet: `lab.py decide {e}` first")
    add(d / "decided.jsonl", {**rows[-1], "t": now(), "method": m})
    log(e, f"method of \"{rows[-1]['covers'][0]}\": {m}")
    if m != "none":
        compare(e, m)
    return 0


def line_of(d: Path) -> str:
    """The sentence under `## Line` of the plan: the problem, its cause, the method or measurement that follows, and what ends it."""
    m = re.search(r"^## Line[^\n]*\n(.*?)(?=^## |\Z)", (d / "plan.md").read_text(errors="replace") if (d / "plan.md").is_file() else "", re.S | re.M)
    return " ".join(m.group(1).split()) if m else ""


def take(e: str, r: str, what: str, user: str = "", method: str | None = None) -> int:
    """The researcher's decision after a round, or on the user's own choice: a row of decided.jsonl with the line it is about. It says whether the line has a method of the researcher's own: that one is
    compared with published work now, and its runs wait for it (prior_gate)."""
    d, one = exp(e), lambda x: " ".join(x.split())
    if len(what.split()) < 5:
        return die("--take \"<from each answer, what you took and declined, with the evidence>\"")
    m, line = said_method(method, e), line_of(d)
    if not m:
        return die(METHOD)
    if len(line.split()) < 5:
        return die(f"{e}: write the line in experiments/{e}/plan.md first, above `## Open decisions`: `## Line`, then one sentence: the problem, its most likely cause, the method or measurement that follows, and what would end it")
    if user:
        words = Path("process/goal_sources.md")
        if one(user) not in one(words.read_text(errors="replace") if words.is_file() else ""):
            return die("--user: these words are not in process/goal_sources.md: write the user's quote there first, as it was said")
    elif not re.fullmatch(r"i\d+", r) or not (d / "ideas" / r).is_dir():
        return die(f"lab.py decide {e} iN --take: which round? (ideas/iN)")
    elif why := (f"round {r} was decided on already: another line is asked about again" if r in [x.get("round") for x in jsonl(d / "decided.jsonl")] else
                f"{rounds(d)[-1].name} came after {r}: decide on that one" if rounds(d) and rounds(d)[-1].name != r and answers(rounds(d)[-1]) else round_state(d / "ideas" / r)):
        return die(why)
    row = {"t": now(), **({"user": one(user), **({"over": rounds(d)[-1].name} if rounds(d) else {})} if user else {"round": r, "answers": answers(d / "ideas" / r)}), "question": asked(d)[0], "line": line, "covers": [line], "take": one(what), "method": m}
    add(d / "decided.jsonl", row)
    log(e, f"DECIDED ({'the user: ' + one(user) if user else r}): {line} -> {one(what)}")
    if m != "none":
        compare(e, m)
    print((f"{e} still owes:\n" + "\n".join(o) + "\n" if (o := owed(d)) else "") + f"what you took from this round for later: `lab.py owe {e} \"<what, and before what>\" --from {r or 'user'}`"
          + ("" if user else "\nnow tell the user in plain Korean: what each model says the work rests on and gives up, what you chose, and where you differ from one of them and why"), file=sys.stderr)
    return 0


def underway(d: Path) -> bool:
    """Began before `lab.py decide` and has no row yet."""
    import partner
    return not (d / "decided.jsonl").is_file() and (partner.ran(d) or partner.begun(partner.turns(d)))


def decide_gate(d: Path) -> str:
    """'' when a GPU run may start: the line it belongs to was decided on with the other models (or by the user) and no answers wait to be read, else why not. Tests inside the line are the researcher's. One decided before
    01-02 has no line on record: it goes on, its question unchanged, until its next course."""
    import partner
    if partner.OFF:
        return ""
    e, rows = d.name, jsonl(d / "decided.jsonl")
    if underway(d):
        add(d / "decided.jsonl", {"t": now(), "round": None, "question": asked(d)[0], "covers": [""], "take": "under way before `lab.py decide`"})
        return ""
    if why := open_round(d):
        return f"{e}: {why}"
    how = f"`lab.py decide {e}` (two models, 5 to 9 minutes; go on with other work), then the line in plan.md and `--take`. What the user chose themselves: `lab.py decide {e} --user \"<their words>\" --take \"...\" --method ...`"
    if rs := rounds(d):
        if "still runs" in round_state(rs[-1]):
            how = f"ideas/{rs[-1].name} is being answered: an ENDED line tells you"
    if not rows:
        return f"{e}: what it rests on and how it starts is decided with the other models before its first GPU run: {how}"
    last, line = rows[-1], line_of(d)
    asks = partner.same(asked(d)[0], last["question"])
    if asks and ("line" not in last or line == last["line"]):     # word for word: a cause or a bar changes in two words, and the sentence is written by a decision only
        return ""
    if asks and line:
        how = "put that sentence back, or " + how
    what = f"the line of work is another (\"{line or 'no `## Line` in plan.md'}\") than what was decided last ({last['t']}: \"{last['line']}\")" if asks else f"the Question line is another than when it was decided last ({last['t']}: \"{last['question']}\")"
    return f"{e}: {what}. A new one is decided with the other models first: {how}"


def questions() -> list:
    """The questions put to the user and not answered yet, newest first: [{n, t, track, q}] (process/asked.jsonl; tcq_sens 12-29: the status said nothing to do while one waited 4 h)."""
    rows = jsonl(Path("process/asked.jsonl"))
    done = {r.get(k) for r in rows for k in ("answered", "dropped")}
    return sorted((r for r in rows if r.get("q") and r["n"] not in done), key=lambda r: -r["n"])


def beside(r: dict, a: str, b: str) -> str:
    """What stands with a question: the answer advised, and what goes on meanwhile (older questions have neither)."""
    return "".join(x + r[k] for x, k in ((a, "advise"), (b, "meanwhile")) if r.get(k))


def ask(q: str = "", answered: str = "", drop: str = "", advise: str = "", meanwhile: str = "") -> int:
    """A question to the user never stands alone (01-01: ten waited, some for two days, and nothing said what the researcher would choose or what went on)."""
    f = Path("process/asked.jsonl")
    if n := answered or drop:
        if not n.isdigit() or int(n) not in {r["n"] for r in questions()}:
            return die(f"lab.py ask {'--answered' if answered else '--drop'} {n}: no open question of that number (`lab.py ask` lists them)")
        if drop and not q:
            return die(f'lab.py ask --drop {n} "<why it no longer matters>"')
        add(f, {"answered": int(n), "t": now()} if answered else {"dropped": int(n), "why": q, "t": now()})
    elif q.startswith("-"):                                   # `ask --help` stood in the user's status (subset 12-30)
        return die('lab.py ask "<question, whole, in the user\'s words>" | --answered <N> | (nothing: the open ones)')
    elif q:
        if not (advise and meanwhile):
            return die('lab.py ask "<question>" --advise "<the answer you would give, and why>" --meanwhile "<what goes on until they answer | nothing: why>": meanwhile = work they already approved, or a short test that helps them choose; '
                       "never a step that takes one of the answers for given, nor anything they ruled out or kept for themselves. No answer is no permission")
        n = 1 + max([r["n"] for r in jsonl(f) if r.get("q")], default=0)
        add(f, {"n": n, "t": now(), "track": ", ".join(sorted(mine())), "q": q, "advise": advise, "meanwhile": meanwhile})
        print(f"question {n} stands in the user's status; their answer: `lab.py ask --answered {n}`, and their words into process/goal_sources.md")
    else:
        print("\n".join(f"question {r['n']} to the user, {r['t']}{f' [track {k}]' if (k := r.get('track')) else ''}: {r['q']}{beside(r, ' | advised: ', ' | meanwhile: ')}" for r in questions()) or "no question to the user is open")
    return 0


def brief() -> list:
    """Two lines of the hourly status (user 12-21: the hourly check reports the state briefly; written by script, no model call):
    the open investigations with their open runs, and the newest notebook line."""
    closed = closed_exps()
    inv, last = [], (0.0, "")
    for d in sorted(Path("experiments").glob("E-*")):
        if not (d / "log.md").is_file() or d.name in closed:
            continue
        t = (d / "log.md").read_text(errors="replace")
        live = [r for r, x in runs(d).items() if run_state(x)[0] == "live"]
        inv.append(d.name + (f" 실행 {len(live)}" if live else ""))
        m = (d / "log.md").stat().st_mtime
        nb = [x for x in t.split("## Notebook", 1)[-1].splitlines() if x.startswith("- ")]
        if nb and m > last[0]:
            last = (m, f"{d.name} {nb[-1][2:].strip()}")
    owe = [f"{e} {c}" for e, c, _ in owed_checks()]
    out = [(f"조사 {len(inv)}개: " + ", ".join(inv) if inv else "열린 조사 없음") + (f"; 답할 검증: {', '.join(owe)}" if owe else "")]
    if last[1]:
        out.append(f"최근 ({time.strftime('%H:%M', time.localtime(last[0]))}): {last[1][:200]}")
    return out


def news(line: str = "", drop: str = "") -> None:
    """An act line into process/check_news.txt at once (after its head line, once, whole or nothing; `drop`: remove lines starting
    with it): the status hook's watcher gives it to the project's owning session (hooks/status-hook.py). Every writer of the file
    (this, review merges, the hourly rewrite) holds process/news.lock."""
    import fcntl
    f = Path("process/check_news.txt")
    try:
        with open("process/news.lock", "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            t = f.read_text(errors="replace") if f.is_file() else f"{time.strftime('%Y-%m-%d %H:%M')} news\n"
            head, _, rest = t.partition("\n")
            body = [ln for ln in rest.splitlines() if not (drop and ln.startswith(drop))]
            if line and line not in body:
                body.insert(0, line)
            new = head + "\n" + "".join(ln + "\n" for ln in body)
            if new != t:
                tmp = f.with_name(f"check_news.txt.tmp{os.getpid()}")
                tmp.write_text(new)
                os.replace(tmp, f)
    except OSError:
        pass


READ = "read its result, then the open decisions whose reason it changes and the Queue, before you choose more work"
READ_SINCE = time.mktime(time.strptime("2026-12-27T22:00:00", "%Y-%m-%dT%H:%M:%S"))      # an end told before keeps its words: other words would tell it again


def ended_text(x: dict) -> str:
    """The ENDED line of a run's end row (the same text from reconcile at once and from the hourly check: told once)."""
    t = x.get("end") or x.get("seen") or time.time()
    return (f"ENDED {time.strftime('%m-%d %H:%M', time.localtime(float(t)))} {x.get('run_id')} {x.get('status')} rc={x.get('rc')}: "
            f"{'an end was not seen (' + ', '.join(j for j, s in x['slurm'].items() if s == 'GONE') + '): check its outputs' if x.get('slurm') and x.get('status') == 'unknown' else 'it is gone and left no exit code (killed, or its machine went down): check its log and outputs' if x.get('seen') and x.get('status') == 'unknown' else 'it was withdrawn before it started: nothing ran, 0 GPU-h' if x.get('status') == 'cancelled' else READ if float(t) >= READ_SINCE else 'read its result and take the next step'}")


GROUP_S, GROUP_SINCE = 60, os.environ.get("KIT_GROUP_SINCE", "2026-12-27T18:00:00")      # runs launched before it are told one by one


def groups(rows: list) -> list:
    """The runs of an investigation that were launched together, from its jobs.jsonl in the order written: each within GROUP_S seconds of the one before, while one of
    them was open (all ended = closed: what comes after is another group). [{"runs": [ids], "ends": [end rows]}]; one run alone is a group of one."""
    out, of, last = [], {}, 0.0
    for x in rows:
        r = x.get("run_id")
        if x.get("event") == "launch":
            try:
                t = time.mktime(time.strptime(x.get("launched") or "", "%Y-%m-%dT%H:%M:%S"))
            except ValueError:
                t = 0.0
            g = out[-1] if out else None
            if not (g and t and str(x["launched"]) >= GROUP_SINCE and 0 <= t - last <= GROUP_S and g["since"] and len(g["ends"]) < len(g["runs"])):
                g = {"runs": [], "ends": [], "since": str(x.get("launched") or "") >= GROUP_SINCE}
                out.append(g)
            g["runs"].append(r)
            of[r], last = g, t
        elif x.get("event") == "end":
            g = of.get(r)
            if g is None:                                # a hand-written or older row
                g = of[r] = {"runs": [r], "ends": [], "since": False}
                out.insert(0, g)
            g["ends"] = [y for y in g["ends"] if y["run_id"] != r] + [x]
    return out


def short(ids: list) -> str:
    """r3-r6, r9: every number is in it."""
    ns, out = sorted(int(i.rsplit("-r", 1)[1]) for i in ids), []
    for n in ns:
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(f"r{a}" if a == b else f"r{a}-r{b}" for a, b in out)


def group_ends(g: dict, hourly: bool = False) -> list:
    """[(when, ENDED line)] of a group, the same from the end row at once and from the hourly check. Alone: its end. Together: a run that did not end well at once,
    the others, what the session itself withdrew too (12-27: 132 lines in three hours told it so), in one line with the last end (actquant 12-26: 768 runs in a day woke the researcher 349 times; so about 170). `hourly`: what is done of a group still open, so nothing is held over an hour."""
    ends, at = g["ends"], lambda x: float(x.get("end") or x.get("seen") or 0)      # seen: when a run that left no exit code was found gone (12-27: five such ends told nobody, or "01-01 09:00")
    said = [x for x in ends if x.get("status") != "unknown" or x.get("slurm") or x.get("seen")]
    whole = len(ends) == len(g["runs"])
    slow = f" SLOW CARD: {slow}{STACK}" if whole and (slow := stacks(Path("experiments") / g["runs"][0].rpartition("-r")[0], g["runs"])) else ""
    if len(g["runs"]) == 1:
        return [(at(x), ended_text(x) + slow) for x in said]
    out = [(at(x), ended_text(x)) for x in said if x.get("status") not in ("done", "cancelled") and not (whole and x is ends[-1])]
    done = [x["run_id"] for x in ends if x.get("status") == "done"]
    if not (whole or hourly and done):
        return out
    t = max(at(x) for x in ends if whole or x.get("status") == "done")
    e, _, k = g["runs"][-1].rpartition("-r")
    by = {}
    for x in ends:
        by.setdefault("done" if x.get("status") == "done" else f"{x.get('status')} rc={x.get('rc')}", []).append(x["run_id"])
    text = f"ENDED {time.strftime('%m-%d %H:%M', time.localtime(t or time.time()))} {e} {len(g['runs'])} runs launched together ({short(g['runs'])})"
    text += (", all ended: " + "; ".join(f"{s} {short(i)}" for s, i in by.items()) + ": " + (READ.replace("its result", "their results together") if t >= READ_SINCE else "read their results together and take the next step")) if whole else \
        f", done so far: {short(done)}; the others are still open, one line comes when the last has ended"
    return out + [(t, text + slow)]


def end_news(rid: str) -> list:
    """What the end row just written says to the session."""
    d = Path("experiments") / rid.rpartition("-r")[0]
    g = next((g for g in groups(jsonl(d / "jobs.jsonl")) if rid in g["runs"]), None)
    if not g:
        return []
    lines = [ln for _, ln in group_ends(g)]
    return lines[-1:] if len(g["ends"]) == len(g["runs"]) else [ln for ln in lines if f" {rid} " in ln]


def recent_ends(hours: float = 3) -> list:
    """The ENDED lines younger than `hours`, from the end rows (the durable record: a line lost between the row
    and the news comes back at the next hourly check). A submit-only wrapper's end is no run end."""
    return sorted(ln for f in Path("experiments").glob("E-*/jobs.jsonl") for g in groups(jsonl(f)) for t, ln in group_ends(g, True) if time.time() - t < hours * 3600)


def idle_gpus() -> list:
    """The GPU IDLE lines of runs still open whose spell goes on, from their records: the hourly check writes the news anew."""
    out = []
    for f in Path("experiments").glob("E-*/runs/r*/gpu_idle.json"):
        d = f.parents[2]
        x = runs(d).get(f"{d.name}-{f.parent.name}")
        if x and run_state(x)[0] == "live":
            try:
                out += [r["line"] for r in json.loads(f.read_text()).values() if r.get("line") and "since" in r and time.time() - r["last"] < 1800]
            except (OSError, ValueError):
                pass
    return out


LOSS_H, LOSS_UTIL = 4.0, 85


def program(x: dict) -> str:
    """The script a run starts, the innermost one its command names (the launchers around it are shared by many programs)."""
    return (re.findall(r"([\w.-]+\.(?:sh|py))\b", str(x.get("cmd") or "")) or ["(no script)"])[-1]


def stacks(d: Path, runs_: list | None = None, script: str = "") -> str:
    """Where a program's time went while its card was not busy (gpus.stack), in words: of the programs these runs were looked at in, or the last look at one script. "" when nobody looked."""
    import gpus
    out = []
    for f in sorted((d / "gpu_stacks").glob("*.json"), key=lambda f: f.name.rsplit(".", 3)[1:]):
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        k = f.name.rsplit(".", 3)[0]
        if r.get("top") and r["util"] < gpus.LOW and (k == script if script else r["run"] in (runs_ or [])):
            out.append(f"{k}, looked at for 10 s with its card {r['util']} % busy: " + ", ".join(f"{s} % in {w}" for s, w in r["top"])
                       + (f" (only {r['samples']} of 200 samples at work: it mostly waits, for a disk, another process or the network)" if r["samples"] < 100 else ""))
    return "; ".join(out[-1:] if script else out)


STACK = " (of the samples; a line that reads from the card, .item() or .cpu(), also waits for what was queued before it). Repair that and time the same input before and after, before this code runs again"


def gpu_loss(e: str) -> None:
    """One GPU LOSS line each time the cards an investigation's runs held have done nothing for LOSS_H more card-hours, over all its runs: a loss adds up over dozens of short runs of
    one engine under changing names, at 45 to 80 % (12-30 to 12-31: 70 of 187 card-hours in one project, no single run bad enough for the rule of 15 slow minutes before this one).
    Programs over LOSS_UTIL % count for nothing. gpu_loss.json in its folder holds what was counted at the last line; without it the count begins now."""
    import fcntl

    import gpus
    d = Path("experiments") / e
    f = d / "gpu_loss.json"
    try:
        if time.time() - f.stat().st_mtime < gpus.LOOK:          # nothing new to count since another run of it looked
            return
    except OSError:
        pass
    with f.open("a+") as h:
        try:
            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return
        h.seek(0)
        try:
            old = json.loads(h.read())
        except ValueError:
            old = {}
        now: dict = {}
        for rid, x in runs(d).items():
            try:
                rec = json.loads((d / "runs" / rid.rsplit("-", 1)[-1] / "gpu_use.json").read_text())
            except (OSError, ValueError):
                continue
            a = now.setdefault(program(x), [0, 0.0, 0])
            for v in (v for r in rec.values() for v in r["hours"].values()):
                a[0], a[1] = a[0] + v[0], round(a[1] + v[1], 2)
            a[2] += 1
        new = {**old, "at": old.get("at") or int(time.time()), "seen": old.get("seen", now)}
        since = {k: [p - q for p, q in zip(v, new["seen"].get(k, [0, 0, 0]))] for k, v in now.items()}
        bad = {k: v for k, v in since.items() if v[0] > 0 and v[1] / v[0] < LOSS_UTIL}
        n, u = (sum(v[i] for v in bad.values()) for i in (0, 1))
        ln = ""
        if n and gpus.lost(n, u) >= LOSS_H:
            total = new.get("total", 0) + gpus.lost(n, u)
            top = sorted(bad.items(), key=lambda x: -gpus.lost(*x[1][:2]))[:3]
            ln = (f"GPU LOSS {e}: since {time.strftime('%m-%d %H:%M', time.localtime(new['at']))} its cards did nothing for {gpus.lost(n, u):.1f} of {n * gpus.LOOK / 3600:.1f} card-hours held"
                  + (f" ({total:.0f} h over {new['times'] + 1} such lines)" if new.get("times") else "") + ": "
                  + ", ".join(f"{k} {gpus.lost(*v[:2]):.1f} h at {v[1] / v[0]:.0f} %" for k, v in top) + "." + (f" Where the time goes: {at}{STACK}." if (at := next((s for k, _ in top if (s := stacks(d, script=k))), "")) else "") + f" {LOSS}")
            new.update(at=int(time.time()), seen=now, total=round(total, 2), times=new.get("times", 0) + 1, lines=[*new.get("lines", []), [int(time.time()), ln]][-20:])
        h.seek(0)
        h.truncate()
        h.write(json.dumps(new) + "\n")
    if ln:
        news(ln)


LOSS = ("Every further run of this code pays it again: before the next one, time one run by its phases (loading, work on the CPU, copies, the card at work), repair what the card waits for "
        "(a loop over items or layers, tensors in host memory, one item at a time, one process on a card that holds several) and compare the time for the same result. Where it must be so, the measured phases go in the notebook, not the utilization alone")


def gpu_losses(hours: float = 3) -> list:
    """The GPU LOSS lines younger than `hours`, from their records: the hourly check writes the news anew, and counts what the last runs lost after the last look of any wrapper."""
    out = []
    for f in Path("experiments").glob("E-*/gpu_loss.json"):
        try:
            if time.time() - f.stat().st_mtime < hours * 3600:
                gpu_loss(f.parent.name)
            out += [ln for t, ln in json.loads(f.read_text()).get("lines", []) if time.time() - t < hours * 3600]
        except (OSError, ValueError):
            continue
    return out


def prior_track(k: str) -> str:
    """The track whose session asked for a candidate's comparison ("" the lead)."""
    f = PRIOR_NEW / k / "track"
    return f.read_text().strip() if f.is_file() else ""


def ended(kind: str, e: str, k: str) -> None:
    """A model call of an investigation has ended (its wrapper runs this): one line to the news. An ideas round speaks when its last angle ends."""
    d = exp(e) if e != "new" else Path()
    at = time.strftime("%m-%d %H:%M")
    if kind == "ideas":
        r, a = k.split("/", 1)
        (d / "ideas" / r / a / "ended").write_text(now() + "\n")
        if all((x / "ended").is_file() for x in (d / "ideas" / r).iterdir() if x.is_dir()):
            got = sum(1 for x in (d / "ideas" / r).glob("*/answer.md") if x.stat().st_size > 200)
            news(f"ENDED {at} ideas {e} {r} ({got} answers): read ideas/{r}/*/answer.md" + (f" whole: what the work rests on, what is given up and which line follows, by models that saw nothing of yours ({(d / 'ideas' / r / 'course').read_text().strip()}). Where they differ from what you do, the user's words or the evidence decide, one answer alone is enough; write the line under "
                 f"`## Line` in plan.md and its tests first in `## Open decisions`, then `lab.py decide {e} {r} --take \"...\" --method \"<sentence>\"|none` (new GPU runs wait for it), and tell the user what each said and what you chose"
                 if (d / "ideas" / r / "course").is_file() else "; the notebook says what you take, set aside and why"))
    elif kind == "prior":
        p = (PRIOR_NEW if e == "new" else d / "prior") / k
        v, way = verdicts(p), f"{PRIOR_NEW if e == 'new' else 'prior'}/{k}"
        prior_end(p)
        k += f" [track {prior_track(k)}]" if e == "new" and prior_track(k) else ""
        go = len(v) == len(SEATS) and set(v.values()) == {"GO"}
        waits = "no run waits for it" if head_of(p).startswith("Settings: ") else "GPU runs wait for it"      # as prior_gate
        if not v:
            news(f"ENDED {at} prior {e} {k} FAILED ({way}/call.log): `lab.py prior {e} {p.name}` asks again")
        else:
            news(f"ENDED {at} prior {e} {k} ({said(p)}): {head_of(p)}: read {way}/answer.md whole; "
                 + ("one notebook line names what is already published (never claimed as new) and the rival still owed (`lab.py owe`, --from " + p.name + ")" if go else f'weigh both and decide before it is recommended or opened: `lab.py prior new {p.name} --decide "<what you do and why>"`' if e == "new" else
                    f'weigh both and decide: `lab.py prior {e} {p.name} --decide "<what you do and why>"` ({waits})'))
    else:                                                # a read or check that was still out when those commands were retired (12-23)
        news(f"ENDED {at} {kind} {e} {k}: read its answer ({kind}s/{k}/)")


def wrap(cmd: list, kind: str, e: str, k: str) -> list:
    """The call, then its end line (a completion wrapper, not a poller)."""
    me = shlex.quote(str(Path(__file__).resolve()))
    return ["bash", "-c", f'"$@"; rc=$?; {shlex.quote(sys.executable)} {me} ended {kind} {e} {shlex.quote(k)} >/dev/null 2>&1; exit $rc',
            "x", *cmd]


def choose(rid: str, pick: str, why: str, test: str, blockers: dict, where_: str = "") -> int:
    """The researcher's one answer to a project review (user 12-21: two sessions of one project chose D1 and D2 for the same review, one
    of them in a file no reader opens): one row in the root decisions.jsonl; a second choice for the same review is refused. The test, and each blocker whose answer does not begin with
    "done", become rows of what the investigation owes (`owe`)."""
    f = Path("process/review") / rid / "findings.md"
    if not f.is_file():
        return die(f"no review {rid} (process/review/{rid}/findings.md)")
    import fcntl
    sys.path.insert(0, str(HERE))
    import review
    text = f.read_text(errors="replace")
    ds, ids = set(re.findall(r"^## (D\d+)\b", text, re.M)), set(re.findall(r"^## (B\d+)\b", text, re.M))
    if not why or not test or not (set(re.findall(r"\bD\d+\b", pick)) <= ds and (re.search(r"\bD\d+\b" + ("|^both$" if len(ds) == 2 else ""), pick) and ds
                                                                                   or pick.startswith("own:"))):
        return die(f'lab.py choose {rid} <{" | ".join(sorted(ds)) or "no D id"} | {"both" if len(ds) == 2 else "several as one (D1 D3)"} | "own: ..."> --why "..." --test "<the next decisive '
                   f'test>" [--blocker B1="..."]')
    if ids - set(blockers) or set(blockers) - ids:
        miss = " ".join(f'--blocker {b}="..."' for b in sorted(ids - set(blockers)))
        return die(f"resolve every blocker and only those ({', '.join(sorted(ids)) or 'none'}): {miss}")
    open_ = [x.parent.name for x in Path("experiments").glob("E-*/log.md") if x.parent.name not in closed_exps()]
    names = lambda t: {x for x in re.findall(r"E-\d+", t) if x in open_}
    e = where_ or (next(iter(names(test))) if len(names(test)) == 1 else "") or (open_[0] if len(open_) == 1 else "")
    if open_ and e not in open_:
        return die(f"--for E-NNNN: the open investigation that owes this test ({', '.join(sorted(open_))})")
    with open("process/decisions.lock", "a") as lk:     # read, check and append as one (two sessions at once)
        fcntl.flock(lk, fcntl.LOCK_EX)
        if why_not := not_answerer():                    # a lead that opened while this one waited
            return die(why_not)
        had = review.rows_answering().get(rid)
        if had:
            return die(f"review {rid} already answered: {json.dumps(had)[:400]}")
        for to, x, src in [(e, test, f"review {rid} {'own' if pick.startswith('own:') else pick}")] + [(next(iter(names(x))) if len(names(x)) == 1 else e, f"{b}: {x}", f"review {rid} {b}")
                                                                      for b, x in sorted(blockers.items()) if not re.match(r"done\b", x, re.I)]:
            if to and not any(y.partition("): ")[2] == " ".join(x.split()) for y in owed(exp(to))):
                owe(to, x, src)                          # before the answer's row: one cut off here is answered again, and nothing is owed twice
        add(Path("decisions.jsonl"), {"review": f"process/review/{rid}", "time": now(), "chosen": pick, "why": why, "test": test,
                                      **({"blockers": blockers} if blockers else {})})
    print(f"written down as owed by this command, not to be added again:\n" + "\n".join(x for t in open_ for x in owed(exp(t)) if f"review {rid} " in x) + f"\nwhat is already done: `lab.py owe {e} --done N \"<result>\"`" if e else "no investigation is open to owe the test: after `lab.py new`, `lab.py owe E-NNNN \"<the test>\" --from \"review " + rid + "\"`")
    print(f"review {rid}: {pick} chosen; now tell the user each direction and what you do")
    return 0


def main(a: list) -> int:
    if not a:
        print(__doc__)
        return 1
    c, r = a[0], a[1:]
    if {"-h", "--help"} & set(a[:a.index("--")] if "--" in a else a):       # before anything starts: `ideas E-NNNN --help` was a paid round of three models (actquant 12-30)
        own = re.findall(rf"^  lab\.py {re.escape(c)}\b.*(?:\n {{4,}}.*)*", __doc__, re.M)
        print("\n".join(own) or __doc__)
        return 0
    def opt(name, default=None):
        if name in r:
            i = r.index(name)
            v = r[i + 1] if i + 1 < len(r) else default
            del r[i:i + 2]
            return v
        return default
    if c == "track":
        return track(r)
    if c == "tell" and len(r) >= 2:
        return tell(r[0], " ".join(r[1:]))
    e = next((x for x in (r[:r.index("--")] if "--" in r else r) if re.fullmatch(r"E-\d+", x)), "")
    if e and c in ("log", "budget", "run", "result", "close", "ideas", "prior", "decide", "owe") and (why := not_yours(c, e)):
        return die(why)
    if c == "choose" and (why := not_answerer()):
        return die(why)
    if c == "new" and r:
        g, b = opt("--goal", ""), opt("--budget")
        if not g or b is None:
            return die('lab.py new "<question>" --goal "<charter sentence it serves>" --budget <GPU-h>')
        return new(r[0], g, float(b))
    if c == "log" and len(r) >= 2:
        log(r[0], " ".join(r[1:]))
        return 0
    if c == "budget" and len(r) == 2:
        log(r[0], f"budget -> {float(r[1]):g} GPU-h")
        return 0
    if c == "run" and r and "--" in r:
        i = r.index("--")
        head, cmd = r[:i], r[i + 1:]
        r = head
        g, h, n, on = opt("--gpus", "0"), opt("--hours"), opt("--note", ""), opt("--on", "")
        els, rd = opt("--elsewhere", ""), opt("--read", "")
        if h is None or not r:
            return die("lab.py run E-NNNN --gpus N --hours H [--on host:gpu,... | --on host | --elsewhere \"<kind>: <why>\"] [--note \"<why>\"] [--read \"<regex>\"] -- <cmd...>")
        return run(r[0], int(g), float(h), n, cmd, on, els, rd)
    if c == "readout" and len(r) == 2:                              # the status hook, when it tells a run's end
        return readout(*r)
    if c == "snap" and len(r) in (2, 3):                            # the wrapper of a queued run, never by hand
        return snap(*r)
    if c == "result" and len(r) >= 2:
        rk = opt("--run", "")
        return result(r[0], " ".join(r[1:]), rk)
    if c in ("review", "read", "check", "answer"):
        return die(f"lab.py {c} is retired (12-23): Codex follows every investigation by itself (partner/pN.md: the plan, changed code, ended runs, results, the close); write what you take in the notebook")
    if c == "partner" and len(r) == 1:                  # a run's wrapper, after its end row
        tell_partner(r[0])
        return 0
    if c == "pending":                                  # the hourly check's act lines (CHECK ...); evidence of a closed one
        for x in closed_exps():                          # whose checks are all settled is released here (the one transition)
            if (Path("experiments") / x).is_dir() and not pending(Path("experiments") / x):
                release(Path("experiments") / x, x)
        import partner
        for e, ck, _ in owed_checks():
            print(partner.act(e, ck))
        shut = closed_exps()
        for d in sorted(Path("experiments").glob("E-*")):   # a worker that died, a call that failed: started again
            if d.name not in shut or (d / "partner").is_dir():
                tell_partner(d.name)
            if d.name not in shut and (d / "log.md").is_file():
                look_soon(d.name)
        return 0
    if c == "close" and len(r) >= 2:
        return close(r[0], " ".join(r[1:]))
    if c == "ideas" and r:
        o = [opt(k, "") or "" for k in ("--angle", "--judge", "--facts", "--mine")]
        if "--ask" in r:
            return die(f"lab.py ideas --ask is gone: what the work rests on is `lab.py decide {r[0]}`; how to take one measured loss, `lab.py ideas {r[0]}`")
        if len(r) > 1:                                  # a word nobody reads starts no paid round
            return die(f"lab.py ideas: not understood: {' '.join(r[1:])} (`lab.py ideas --help`)")
        return ideas(r[0], o[0], "", *o[1:])
    if c == "decide" and r:
        what, user, method = (opt(k) for k in ("--take", "--user", "--method"))
        if method is not None and what is None and user is None and len(r) == 1:
            return branch(r[0], method)
        if what is not None or user is not None:
            if len(r) > (1 if user else 2):
                return die("lab.py decide E-NNNN iN --take \"...\" --method \"...\"|none | --user \"...\" --take \"...\" --method \"...\"|none (the tests and what follows each outcome stand in plan.md)")
            return take(r[0], r[1] if len(r) > 1 else "", what or "", user or "", method)
        if method is not None or len(r) > 1:
            return die(f"lab.py decide: not understood: {' '.join(r[1:])} (the two models get the user's words and the results, nothing of yours; a cause or a method of a result to think about: `lab.py ideas`)")
        return ask_all(r[0])
    if c == "owe" and r:
        src = opt("--from")
        for flag, word in (("--done", "done"), ("--drop", "dropped"), ("--move", "moved")):
            if flag in r:
                ns = opt(flag) or "?"
                return owe(r[0], over_=ns, how=" ".join(r[1:]), done=word)
        return owe(r[0], " ".join(r[1:]), src or "")
    if c == "prior" and r:
        if "--decide" in r:
            w = opt("--decide", "")
            return decide(r[0], r[1] if len(r) > 1 else "", w or "")
        return prior(r[0], " ".join(r[1:]))
    if c == "look" and len(r) == 1:                     # the hourly check, never by hand
        return look(r[0])
    if c == "news" and r:
        news(" ".join(r))
        return 0
    if c == "ended" and len(r) == 3:                    # a call's wrapper (wrap)
        ended(*r)
        return 0
    if c == "where" and len(r) == 3:                    # a run's wrapper, after its command (rc r[2])
        return where(r[0], r[1], int(r[2]))
    if c == "where" and len(r) == 4 and r[2] == "--beside":    # beside a run's command (its wrapper's pid)
        return where(r[0], r[1], None, int(r[3]))
    if c == "choose" and r:
        bl = {}
        while "--blocker" in r:
            k, _, v = (opt("--blocker", "") or "").partition("=")
            bl[k.strip()] = v.strip()
        w, ts, fo = opt("--why", ""), opt("--test", ""), opt("--for", "")
        if len(r) >= 2:
            return choose(r[0], " ".join(r[1:]), w or "", ts or "", bl, fo or "")
    if c == "ask":
        a = [" ".join((opt(k, "") or "").split()) for k in ("--answered", "--drop", "--advise", "--meanwhile")]
        return ask(" ".join(" ".join(r).split()), *a)
    if c == "brief":
        print("\n".join(brief()))
        return 0
    if c == "status":
        return status("--resume" in r, next((x[5:] for x in r if x.startswith("--of=")), ""))
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
