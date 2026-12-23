#!/usr/bin/env python3
"""The lab (user 12-20; the only way the kit runs since 12-21): one researcher session owns an investigation from question to scored result; ideas
from other models are input, never a gate; checks sit on results, not on intentions. This script keeps the records and starts runs and
checks; it decides nothing. Run from the project root.

  lab.py new "<question>" --goal "<charter sentence it serves>" --budget <GPU-h>   -> experiments/E-NNNN/log.md (prints the id); starts `prior`
  lab.py prior E-NNNN            one Codex call: has published work already answered its question (prior/kN/answer.md)? Input only; again after a rewrite
  lab.py log E-NNNN "<text>"     one dated line in its notebook (hypothesis, design, result, change of mind, a Fable or consult use)
  lab.py run E-NNNN --gpus N --hours H [--on host:gpu,...] [--note "<why>"] -- <cmd...>   (argv kept as given; one quoted word = a shell line)
                                 --on: the run owns those GPUs from start to end (a lock per host:gpu, shared by every project of this
                                 user on this machine); queued behind the `--on` run holding one, it starts when that run ends
                                 starts the command detached with provenance (code snapshot + sha, git HEAD, command, GPUs, hours) in
                                 experiments/E-NNNN/runs/rK/, a jobs.jsonl line the wait follows, a keep.jsonl row until close; refused
                                 when the reserved GPU-h would pass the budget (`lab.py budget E-NNNN <GPU-h>` raises it, logged).
  lab.py result E-NNNN "<numbers against what>" [--run rK]   every scored outcome, failures too (results.jsonl + notebook)
  (Codex astra follows an investigation by itself: its plan before the first GPU run, changed code, ended runs, results, the close:
                                 scripts/partner.py. review, read, check and answer are for investigations opened before 12-22 23:00.)
  lab.py review E-NNNN <step.md> [--medium]   Codex astra (low; medium for a large or irreversible step) reviews a plan, a start or
                                 a decision before it is taken; the researcher answers each point with `lab.py answer E-NNNN vN "<..>"`.
                                 The first GPU run of an investigation opened after LAB_REVIEW_SINCE waits until a review is answered
                                 (user 12-20); nothing waits for agreement.
  lab.py ideas E-NNNN [--angle decision|design|outside|problem]   blind authors, one call each (Codex astra, Claude Opus, Gemini Neon when on
                                 else Claude Fable, rotating over the angles), on a frozen packet (question, results, charter, user words,
                                 facts.md if you wrote one, closed investigations), not the notebook: where gain is possible and how to
                                 take it. The first full round adds `problem`: one author with the goal but without the question looks for
                                 a better problem (prompts/lab_problem.md). Default all three angles; --angle for one. Input only: you decide and log what you take.
  lab.py read E-NNNN "<question, and what each outcome means>" --runs r3,r4   when runs a decision rests on have ended: Codex astra reads
                                 their raw outputs at the same time as you, blind to your reading (reads/aN/read.md); nothing waits for it.
  lab.py check E-NNNN <finding.md>  an independent check (Codex astra, read-only): consistent / problem / unclear, with the level it reached
                                 (inspected / recomputed / rerun needed). It blocks nothing; the finding is reported with its level.
  lab.py close E-NNNN "<what was learned>"   outcomes.jsonl row; closes at once, provisional while a check or the partner's closing turn is
                                 open; said once more when that turn differs: the last word
                                 (its evidence kept until then)
  lab.py answer E-NNNN vN|cK "<...>" [--learned "<corrected>"]   a review or a check answered; --learned amends what was learned
  lab.py choose <review id> <D1|D2|both|"own: ..."> --why ".." --test ".." [--blocker B1=".."]   the one answer to a 6-hour review
  lab.py news "<line>"           an act line to process/check_news.txt at once (the status hook gives it to the owning session)
  lab.py status [--resume]       open investigations: question, GPU-h used of budget, last entry age, runs, checks (--resume: and the
                                 last four notebook lines of each, for the session-start Resume)
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB_REVIEW_SINCE = 1797753600        # 2026-12-20 17:00 KST: investigations opened before it start without a review
LAB_IDEAS_SINCE = 1797829200         # 2026-12-21 14:00 KST: investigations opened after it start after a plan review with an ideas round
LAB_READ_SINCE = 1797935756          # 2026-12-22: runs that end after it get the `lab.py read` hint in their ENDED line (no old line is told again)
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
    ns = [int(m.group(1)) for p in Path("experiments").glob("E-*") if (m := re.fullmatch(r"E-(\d+)", p.name))]
    e = f"E-{(max(ns) if ns else 0) + 1:04d}"
    d = Path("experiments") / e
    for s in ("code", "runs"):
        (d / s).mkdir(parents=True, exist_ok=True)
    (d / "log.md").write_text(f"# {e} (lab investigation)\n- Question: {q.strip()}\n- Goal line: {goal.strip()}\n"
                              f"- Budget: {budget:g} GPU-h\n- Opened: {now()}\n\n## Notebook\n")
    print(e)
    print(f"next: experiments/{e}/plan.md (what is measured first, against what, what each result changes); the first GPU run hands it to the partner. "
          f"`lab.py ideas {e}` when a loss or a cause is in hand, or earlier if you want it", file=sys.stderr)
    if not os.environ.get("KIT_NO_PRIOR"):
        prior(e)
    return 0


def asked(d: Path) -> tuple:
    """The question and the goal sentence, as the notebook's head has them now."""
    t = (d / "log.md").read_text(errors="replace")
    q, g = re.search(r"^- Question: (.*)", t, re.M), re.search(r"^- Goal line: (.*)", t, re.M)
    return (q.group(1) if q else "?"), (g.group(1) if g else "?")


def start(cmd: list, p: Path, kind: str, e: str, k: str) -> None:
    """A model call of an investigation, detached, on the packet p: its end line comes from the wrapper, its pid is in calls_running.txt."""
    if os.environ.get("LAB_CHECK_CMD"):                       # tests: never a real model
        cmd = ["bash", "-c", os.environ["LAB_CHECK_CMD"], "x", str((p / "answer.md").resolve())]
    with (p / "call.log").open("w") as lf:
        proc = subprocess.Popen(wrap(cmd, kind, e, k), stdin=subprocess.DEVNULL, stdout=lf, stderr=lf, start_new_session=True,
                                env={**os.environ, "KIT_NO_HOOK": "1"})
    with Path("process/calls_running.txt").open("a") as c:
        c.write(f"{proc.pid} lab-{kind}-{e}-{k.replace('/', '-')} {(p / 'answer.md')}\n")


def prior_ok(f: Path) -> bool:
    """An answer of the prior-work check, not an error message: its first lines carry one of the three verdicts of prompts/lab_prior.md."""
    return f.is_file() and bool(re.search(r"ANSWERED|PARTLY|NO CONTRARY EVIDENCE", f.read_text(errors="replace")[:400]))


def prior_done(d: Path) -> Path | None:
    """The newest answered check of the question as it is worded now; None while it runs, failed or the question was rewritten."""
    q, g = asked(d)
    for k in sorted((d / "prior").glob("k*"), key=lambda x: int(x.name[1:]), reverse=True):
        if (k / "question.md").read_text(errors="replace") == f"Question: {q}\nGoal it serves: {g}\n":
            return k / "answer.md" if prior_ok(k / "answer.md") else None
    return None


def prior(e: str) -> int:
    """Has published work already answered the question? One call with nothing else to do (12-23: asked alone it found the paper on 4 of 4
    answered questions; beside other tasks it was skipped, work/1223-problem-test, work/1222-papers)."""
    d = exp(e)
    q, g = asked(d)
    p = d / "prior" / f"k{1 + len(list((d / 'prior').glob('k*')))}"
    p.mkdir(parents=True)
    (p / "question.md").write_text(f"Question: {q}\nGoal it serves: {g}\n")
    (p / "PROMPT.md").write_text((KIT / "prompts" / "lab_prior.md").read_text())
    start(["bash", "-c", f'source scripts/kit.sh; cx "{p.resolve()}" "{(p / "answer.md").resolve()}" "{(p / "answer.jsonl").resolve()}"'], p, "prior", e, p.name)
    print(f"prior-work check {p.name} started: {p}/answer.md in a few minutes (ENDED line); read it before the plan", file=sys.stderr)
    return 0


def opened(d: Path) -> float:
    m = re.search(r"^- Opened: (\d{4}-\d\d-\d\d \d\d:\d\d)", (d / "log.md").read_text(errors="replace"), re.M) if (d / "log.md").is_file() else None
    return time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M")) if m else 0


def by_partner(d: Path) -> bool:
    """Whether Codex follows this investigation by itself (scripts/partner.py) instead of review / read / check / answer."""
    import partner
    return partner.on(d)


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


def snapshot(d: Path, to: Path) -> str:
    code = d / "code"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for p in sorted(code.rglob("*")) if code.is_dir() else []:
            if p.is_file() and p.stat().st_size < 20_000_000:
                t.add(p, arcname=str(p.relative_to(d)))
    (to / "code.tgz").write_bytes(buf.getvalue())
    h = hashlib.sha256()
    for p in sorted(code.rglob("*")) if code.is_dir() else []:
        if p.is_file():
            h.update(str(p.relative_to(code)).encode() + b"\0" + p.read_bytes())
    return h.hexdigest()[:16]


GPU_LOCKS = Path(os.environ.get("KIT_GPU_LOCKS", Path.home() / ".cache" / "rloop" / "gpu_locks"))


def run(e: str, gpus: int, hours: float, note: str, cmd: list, on: str = "") -> int:
    d = exp(e)
    if not cmd:
        return die("lab.py run: give the command after --")
    held = sorted({x.strip() for x in on.split(",") if x.strip()})   # --on host:gpu,...: owned for the whole run, not read from a gap
    if any(not re.fullmatch(r"[\w.-]+:\d+", x) for x in held):
        return die("lab.py run --on: <host>:<gpu>[,<host>:<gpu>...], e.g. gs11:0,gs11:1")
    if held and gpus != len(held):
        return die(f"lab.py run: --gpus {gpus} but --on names {len(held)} GPU(s); give the same count")
    if gpus and unreviewed(d):
        return die(unreviewed(d))
    if gpus and used(d) + gpus * hours > budget_of(d) + 1e-9:
        return die(f"{e}: {round(used(d), 2):g} GPU-h reserved of {budget_of(d):g}; this run adds {gpus * hours:g}. Raise it with "
                   f"`lab.py budget {e} <GPU-h>` (one notebook line says why) or shorten the run")
    k = 1 + max([int(m.group(1)) for r in runs(d) if (m := re.search(r"-r(\d+)$", r))] or [0])
    rid, to = f"{e}-r{k}", d / "runs" / f"r{k}"
    to.mkdir(parents=True, exist_ok=True)
    rev = "" if held else snapshot(d, to)                    # a queued run: taken when it starts (snap), the code may change before
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    line = cmd[0] if len(cmd) == 1 else shlex.join(cmd)        # one word = a shell line; several = argv, kept word for word
    (to / "cmd.txt").write_text(line + "\n")
    logf = to / "log.txt"
    rec = shlex.join([sys.executable, str(Path(__file__).resolve().with_name("watch.py")), "--reconcile"])
    me = shlex.join([sys.executable, str(Path(__file__).resolve())])
    GPU_LOCKS.mkdir(parents=True, exist_ok=True)
    wait = "".join(f'exec {9 + i}>{shlex.quote(str(GPU_LOCKS / x.replace(":", "_")))}.lock; flock {9 + i}; ' for i, x in enumerate(held))
    wait = (f'echo "QUEUED {",".join(held)} $(date +%s)"; ' + wait) if held else ""
    body = f"if {me} snap {e} {rid}; then\n(\n{line}\n); rc=$?; else rc=97; fi" if held else f"(\n{line}\n); rc=$?"     # its own shell: a `cd` or `exit` in it is not the wrapper's
    see = f"( {me} where {e} {rid} --beside $$ > /dev/null 2>&1 & ); " if shutil.which("sbatch") else ""     # not a child: a `wait` in the command never waits for it
    sh = (f'{wait}echo "START $(date +%s)"; {see}{body}; {me} where {e} {rid} $rc 2> /dev/null || echo "EXIT $rc $(date +%s)"; '
          f'{rec} > /dev/null 2>&1; {me} partner {e} > /dev/null 2>&1; exit $rc')   # where: the Slurm jobs it submitted are waited for; only then the EXIT stamp and the end row
    row = {"run_id": rid, "exp": e, "event": "launch", "launched": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "host": socket.gethostname().split(".")[0], "gpus": gpus, "hours": hours, **({"on": held} if held else {}), "log": str(logf), "cmd": line,
           "code_rev": rev, "git": head, "status": "running", "note": note,
           "eta": time.strftime("%Y-%m-%dT%H:%M", time.localtime(time.time() + hours * 3600))}
    add(d / "jobs.jsonl", row)                         # recorded before it starts: a fast run's end row never precedes its launch
    with logf.open("a") as out:
        p = subprocess.Popen(["bash", "-c", sh], stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True)
    add(d / "jobs.jsonl", {"run_id": rid, "event": "started", "pid": p.pid})
    keep({"path": str(to), "for": f"{e} evidence until it closes", "until": "close", "added": now()})
    news(drop="IDLE")                                  # something runs again
    log(e, f"run {rid} started ({gpus} GPU x {hours:g} h, code {rev or 'taken when it starts'}){': ' + note if note else ''}")
    tell_partner(e)
    print(f"{rid} started: pid {p.pid}; log {logf} (an sbatch command: it ends when its Slurm job ends)"
          + (f"; it starts when {', '.join(held)} {'are' if len(held) > 1 else 'is'} free of other `--on` runs (QUEUED / START in the log)" if held else ""))
    return 0


def where(e: str, rid: str, rc: int | None, pid: int = 0) -> int:
    """The Slurm jobs of a run, looked at once a minute from its start (watch.see_jobs writes each down while Slurm knows it). `pid`: beside
    the command, while its wrapper lives; `rc`: after the command, until its last job has ended. 1 when there was none: the wrapper
    stamps its own EXIT. The end row (status, GPU hours) is made from these jobs by watch.py --reconcile alone."""
    import watch
    r, gap = exp(e) / "runs" / rid.rsplit("-", 1)[1], float(os.environ.get("KIT_SLURM_POLL", 60))
    if pid:
        while Path(f"/proc/{pid}").exists() and not (r / "returned").exists():
            watch.see_jobs(r)
            t = time.time() + gap
            while time.time() < t and Path(f"/proc/{pid}").exists() and not (r / "returned").exists():
                time.sleep(min(2, gap))
        return 0
    (r / "returned").write_text(f"{rc}\n")                                  # the watcher beside the command ends; this one goes on
    kids = watch.see_jobs(r)
    add(exp(e) / "jobs.jsonl", {"run_id": rid, "event": "where", "where": "slurm" if kids else "local"})
    if not kids:
        return 1
    while not watch.jobs_over(kids):
        time.sleep(gap)
        kids = watch.see_jobs(r)
    print("Slurm " + " ".join(f"{j}={'GONE (its end was not seen)' if k.get('gone') else k['state']}" for j, k in kids.items()) + f"\nEXIT {rc} {int(time.time())}", flush=True)
    return 0


def snap(e: str, rid: str) -> int:
    """The code snapshot of a queued run (`--on`), taken by its wrapper once it holds its GPUs: the record is what runs (12-22)."""
    d = exp(e)
    add(d / "jobs.jsonl", {"run_id": rid, "event": "snapshot", "code_rev": snapshot(d, d / "runs" / rid.rsplit("-", 1)[1])})
    tell_partner(e)
    return 0


def result(e: str, text: str, rk: str) -> int:
    d = exp(e)
    add(d / "results.jsonl", {"t": now(), "run": rk, "result": text.strip()})
    log(e, f"result{' ' + rk if rk else ''}: {text}")
    tell_partner(e)
    return 0


def read(e: str, ask: str, rs: str) -> int:
    d = exp(e)
    ids = [f"{e}-{x.strip().rsplit('-', 1)[-1]}" for x in rs.split(",") if x.strip()]
    have = runs(d)
    bad = [x for x in ids if x not in have or run_state(have[x])[0] == "live"]
    if not ask.strip() or not ids or bad:
        return die(f'lab.py read E-NNNN "<question, and what each outcome means>" --runs rK[,rL]: ended runs of {e}' + (f" (not ended or unknown: {', '.join(bad)})" if bad else ""))
    p = d / "reads" / f"a{1 + len(list((d / 'reads').glob('a*')))}"
    p.mkdir(parents=True)
    (p / "ask.md").write_text(f"# Question\n{ask.strip()}\n\n# Runs\n" + "".join(
        f"- {x} ({have[x].get('status')}, launched {have[x].get('launched')}): {have[x].get('note') or ''}\n  log: {have[x].get('log')}\n  cmd: {have[x].get('cmd')}\n" for x in ids))
    (p / "PROMPT.md").write_text(((KIT / "prompts" / "review_principle.md").read_text() + (KIT / "prompts" / "lab_read.md").read_text())
                                 .replace("@ROOT@", str(Path.cwd().resolve())).replace("@EXP@", str(d.resolve())))
    q, out = codex(p, "read.md", "medium", f"lab-read-{e}-{p.name}", ("read", e, p.name))
    log(e, f"read {p.name} started on {', '.join(ids)} (Codex astra, blind to our reading): {ask.strip()[:200]}")
    print(f"read {e}/{p.name} started: pid {q.pid}; do your own reading now, then compare with {out}")
    return 0


def check(e: str, finding: str) -> int:
    d = exp(e)
    f = Path(finding)
    if not f.is_file():
        return die(f"{finding}: no such file")
    n = 1 + len(list((d / "checks").glob("c*"))) if (d / "checks").is_dir() else 1
    p = d / "checks" / f"c{n}"
    p.mkdir(parents=True)
    (p / "finding.md").write_text(f.read_text(errors="replace"))
    (p / "root.txt").write_text(str(Path.cwd().resolve()) + "\n")
    (p / "PROMPT.md").write_text(((KIT / "prompts" / "review_principle.md").read_text() + (KIT / "prompts" / "lab_check.md").read_text()).replace("@ROOT@", str(Path.cwd().resolve()))
                                 .replace("@EXP@", str((d).resolve())))
    q, out = codex(p, "check.md", "medium", f"lab-check-{e}-c{n}", ("check", e, f"c{n}"))
    log(e, f"check c{n} started on {f.name} (Codex astra)")
    print(f"check {e}/c{n} started: pid {q.pid}; answer in {out}")
    return 0


def codex(p: Path, name: str, effort: str, label: str, end: tuple = ()):
    out = p / name
    cmd = ["codex", "exec", "-m", "gpt-6.3-astra", "-c", f"model_reasoning_effort={effort}", "--sandbox", "read-only",
           "--skip-git-repo-check", "-C", str(p.resolve()), "--output-last-message", str(out.resolve()),
           "Read PROMPT.md and follow it. For large files grep first and read only the matching lines."]
    if os.environ.get("LAB_CHECK_CMD"):                       # tests: never a real model
        cmd = ["bash", "-c", os.environ["LAB_CHECK_CMD"], "x", str(out.resolve())]
    if end:
        cmd = wrap(cmd, *end)
    with (p / "codex.log").open("w") as lf:
        q = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=lf, start_new_session=True)
    with Path("process/calls_running.txt").open("a") as c:
        c.write(f"{q.pid} {label} {out}\n")
    return q, out


def review(e: str, step: str, effort: str) -> int:
    d = exp(e)
    f = Path(step)
    if not f.is_file():
        return die(f"{step}: no such file")
    n = 1 + len(list((d / "reviews").glob("v*"))) if (d / "reviews").is_dir() else 1
    p = d / "reviews" / f"v{n}"
    p.mkdir(parents=True)
    (p / "step.md").write_text(f.read_text(errors="replace"))
    r = ideas_done(d)
    if r:
        (p / "ideas.txt").write_text(f"{r}\n")
        (p / "step.md").write_text(f.read_text(errors="replace") + f"\n\n## Ideas round {r.name} (blind authors' answers)\n" +
                                   "".join(f"\n### {a.parent.name}\n{a.read_text(errors='replace')}\n" for a in sorted(r.glob("*/answer.md"))
                                           if a.stat().st_size > 200))
    (p / "PROMPT.md").write_text(((KIT / "prompts" / "review_principle.md").read_text() + (KIT / "prompts" / "lab_review.md").read_text()).replace("@ROOT@", str(Path.cwd().resolve()))
                                 .replace("@EXP@", str(d.resolve())))
    q, out = codex(p, "review.md", effort, f"lab-review-{e}-v{n}", ("review", e, f"v{n}"))
    log(e, f"review v{n} started on {f.name} (Codex astra {effort})")
    print(f"review {e}/v{n} started: pid {q.pid}; answer in {out}; then `lab.py answer {e} v{n} \"<each point: taken / not, why>\"`")
    return 0


def answer(e: str, v: str, text: str, learned: str = "") -> int:
    """A review (vN) or a check (cK) answered; for a check, --learned "<corrected sentence>" amends what the investigation learned
    (a new outcomes row; the latest one is what every reader shows)."""
    d = exp(e)
    kind, f = ("check", d / "checks" / v / "check.md") if v.startswith("c") else ("review", d / "reviews" / v / "review.md")
    if not f.is_file():
        return die(f"{e}/{v}: no {kind} answer yet ({f})")
    f.with_name("answered.md").write_text(text.strip() + "\n")
    log(e, f"{kind} {v} answered: {text}")
    if learned and kind == "check":
        add(Path("knowledge/outcomes.jsonl"), {"exp": e, "date": now(), "kind": "lab", "learned": learned.strip(), "amends": v})
        log(e, f"learned amended after {v}: {learned}")
    if e in closed_exps() and not pending(d):
        release(d, e)
    return 0


def pending(d: Path) -> list:
    """Checks of an investigation still owed an act: running, or a problem / unclear verdict without answered.md. Read from the check
    folders every time (a stored list goes stale and misses a check started after the close)."""
    out = []
    if d.name in closed_exps() and by_partner(d):
        import partner
        v = partner.settled(d)
        return [] if not v else [("partner", v)] if v == "running" else [(v, "differs")]
    for c in sorted((d / "checks").glob("c*")) if (d / "checks").is_dir() else []:
        v = verdict(c)
        if (c / "answered.md").is_file() or v.startswith("consistent"):
            continue
        if v == "running" and time.time() - c.stat().st_mtime > 3600:
            v = "failed (no answer after 1 h: run the check again or answer why not)"
        out.append((c.name, v))
    return out


def learned(e: str) -> str:
    """What an investigation learned: its latest outcomes row (a check answer may amend the closing one)."""
    rows = [o for o in jsonl(Path("knowledge/outcomes.jsonl")) if o.get("exp") == e and o.get("kind") == "lab" and o.get("learned")]
    return rows[-1]["learned"] if rows else ""


def closed_exps() -> set:
    """Investigations with a closing outcomes row (an amendment after a check answer is not a close)."""
    return {o.get("exp") for o in jsonl(Path("knowledge/outcomes.jsonl")) if not o.get("amends")}


def owed_checks() -> list:
    """[(E, cK, verdict)] over every investigation, open or closed: the act lines of the hourly check (CHECK ...)."""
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


def unreviewed(d: Path) -> str:
    """'' when the investigation may start a GPU run; else why not (user 12-20: a start is reviewed by Codex first; user 12-21: the
    plan rests on an ideas round, gap -> hypothesis -> idea from the literature, attached to the review that is answered)."""
    if by_partner(d):
        import partner
        return partner.gate(d)
    if opened(d) < LAB_REVIEW_SINCE:
        return ""
    need = opened(d) >= LAB_IDEAS_SINCE
    vs = sorted((d / "reviews").glob("v*")) if (d / "reviews").is_dir() else []
    if any((v / "answered.md").is_file() and (not need or (v / "ideas.txt").is_file()) for v in vs):
        return ""
    first = "" if not need or ideas_done(d) else (f"`lab.py ideas {d.name}` and wait for its answers (gap -> hypothesis -> idea from "
                                                  f"the literature; `no defensible gap` is an answer), then ")
    return (f"{d.name}: its first GPU run waits for a Codex review of the plan, answered: {first}write the plan (question, design, "
            f"comparison, what each result changes, budget; what you took from the ideas and why) to a file, `lab.py review {d.name} "
            f"<file>` (the ideas round is attached), then `lab.py answer {d.name} vN \"...\"`")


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
    """Closes at once (nothing waits); while a check is running or unanswered the conclusion is provisional and the evidence kept."""
    d = exp(e)
    if e in closed_exps() and by_partner(d):             # said once more, after the partner's closing turn: the last word
        import partner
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
    add(Path("knowledge/outcomes.jsonl"), {"exp": e, "date": now(), "kind": "lab", "learned": text.strip()})
    p = pending(d)
    if not p:
        release(d, e)
    log(e, f"closed: {text}" + (f" (provisional until answered: {', '.join(f'{c} {v}' for c, v in p)})" if p else ""))
    tell_partner(e)
    return 0


def owed_text(e: str, c: str, v: str) -> str:
    if c.startswith("p"):
        import partner
        return partner.act(e, c)
    return f"CHECK {e} {c} {v}: answer it (lab.py answer {e} {c} \"...\" [--learned \"<corrected>\"])"


def verdict(c: Path) -> str:
    t = (c / "check.md").read_text(errors="replace") if (c / "check.md").is_file() else ""
    v = re.search(r"^\W*verdict:\s*(\w+)", t, re.M)
    lv = re.search(r"^\W*level:\s*([\w -]+)", t, re.M)
    return f"{v.group(1)} ({lv.group(1).strip()})" if v else ("running" if not t else "no verdict line")


def status(resume: bool = False) -> int:
    closed = closed_exps()
    shown = 0
    for d in sorted(Path("experiments").glob("E-*")):
        if not (d / "log.md").is_file() or d.name in closed:
            continue
        t = (d / "log.md").read_text(errors="replace")
        q = re.search(r"^- Question: (.*)", t, re.M)
        age = (time.time() - (d / "log.md").stat().st_mtime) / 3600
        rs = runs(d)
        live = [r for r, x in rs.items() if run_state(x)[0] == "live"]
        cs = [f"{c.name} {verdict(c)}" for c in sorted((d / "checks").glob("c*"))] if (d / "checks").is_dir() else []
        cs += [f"{v.name} {'answered' if (v / 'answered.md').is_file() else 'to answer' if (v / 'review.md').is_file() else 'running'}"
               for v in sorted((d / "reviews").glob("v*"))] if (d / "reviews").is_dir() else []
        if by_partner(d):
            import partner
            cs += [f"{x['n']} {x['kind']}{' FAILED' if x.get('failed') else ' differs' if x['tell'] else ''}" for x in partner.turns(d)[-4:]]
        print(f"{d.name}: {q.group(1)[:140] if q else '?'}\n  GPU-h {round(used(d), 2):g} of {budget_of(d):g}; last entry {age:.1f} h ago; "
              f"runs {len(rs)} ({len(live)} open: {' '.join(live) or '-'}); results {len(jsonl(d / 'results.jsonl'))}; "
              f"checks / reviews: {'; '.join(cs) or '-'}")
        if resume:                                     # after a compaction: where the researcher stood, from the notebook itself
            for ln in [x for x in t.split("## Notebook", 1)[-1].splitlines() if x.startswith("- ")][-4:]:
                print(f"  {ln[:320]}")
        shown += 1
    if not shown:
        print("no open investigation: `lab.py new \"<question>\" --goal \"<charter sentence>\" --budget <GPU-h>`")
    for e, c, v in owed_checks():
        if e in closed:
            print(f"{e} (closed, provisional): {owed_text(e, c, v)}")
    return 0


ANGLES = ("decision", "design", "outside")


def gemini_on() -> bool:
    """Gemini authors only when kit.json says {"gemini": {"on": true}} (user 12-20: off by default, its weekly quota)."""
    if os.environ.get("KIT_NO_GEMINI"):
        return False
    try:
        cfg = json.loads(Path("kit.json").read_text()).get("gemini") or {}
    except (OSError, ValueError, AttributeError):
        cfg = {}
    return isinstance(cfg, dict) and cfg.get("on") is True


def angle_text(a: str) -> str:
    """One angle of prompts/idea_angles.md, with its common part."""
    f = KIT / "prompts" / "idea_angles.md"
    part = dict(re.findall(r"^## (\w+)\n(.*?)(?=^## |\Z)", f.read_text(), re.M | re.S)) if f.is_file() else {}
    return "\n".join(part.get(k, "").strip() + "\n" for k in (a, "all"))


def ideas(e: str, only: str = "") -> int:
    """Blind authors, one per angle (prompts/idea_angles.md), each in its own call (user 12-21: the idea roles back in lab mode, all three
    by default, one when the researcher picks it). Codex astra, Claude Opus and a third (Gemini Neon when kit.json turns it on, else
    Claude Fable) rotate over the angles with each full call (process/lab_ideas_turn). Each reads a frozen packet, not the notebook
    (Codex review 12-21: the notebook anchors them on the researcher's favourite). Input only: nothing selects or votes."""
    d = exp(e)
    if only and only not in (*ANGLES, "problem"):
        return die(f"--angle: one of {', '.join(ANGLES)}, problem")
    turn_f = Path("process/lab_ideas_turn")
    turn = int(turn_f.read_text().strip() or 0) if turn_f.is_file() else 0
    third = "gemini" if gemini_on() else "fable"
    models = ("codex", "claude", third)                     # model k takes angle (turn + k) % 3
    pick = {ANGLES[(turn + k) % 3]: m for k, m in enumerate(models)} | {"problem": "codex"}
    n = 1 + len(list((d / "ideas").glob("i*"))) if (d / "ideas").is_dir() else 1
    base = d / "ideas" / f"i{n}"
    q, g = asked(d)
    res = (d / "results.jsonl").read_text(errors="replace") if (d / "results.jsonl").is_file() else "(none yet)\n"
    known = []
    for x in sorted(closed_exps()):
        t, p_ = learned(x), pending(Path("experiments") / x) if (Path("experiments") / x).is_dir() else []
        if t:
            known.append(f"- {x}: {t}" + (f" (provisional: check {', '.join(f'{c} {v}' for c, v in p_)})" if p_ else "") + "\n")
    learned_txt = "".join(known)
    template = (KIT / "prompts" / "lab_ideas.md").read_text()
    full = any(len(list(i.glob("*/PROMPT.md"))) >= len(ANGLES) for i in (d / "ideas").glob("i*"))
    problem = "problem"                                       # gets the goal without the question or the facts (user 12-23): an author of its own,
    #                                                           since the three angles need the measured failure (E-0190 came from it)
    started = []
    for a in ([only] if only else ANGLES if full else (*ANGLES, problem)):
        m, p = pick[a], base / a
        p.mkdir(parents=True)
        if a == problem:
            (p / "goal.md").write_text(f"Goal sentence: {g}\n")
        else:
            (p / "question.md").write_text(f"# {e}\n\nQuestion: {q}\nGoal sentence: {g}\n\n## Scored results\n{res}")
        for src, dst in (("CHARTER.md", "CHARTER.md"), ("process/goal_sources.md", "user_words.md"), (f"{d}/facts.md", "facts.md")):
            if Path(src).is_file() and not (a == problem and dst == "facts.md"):
                (p / dst).write_text(Path(src).read_text(errors="replace"))
        (p / "root.txt").write_text(str(Path.cwd().resolve()) + "\n")
        (p / "gap.md").write_text((KIT / "prompts" / "gap.md").read_text())
        subprocess.run([sys.executable, str(HERE / "tried.py"), str(p)], capture_output=True, timeout=120)   # failed / rejected / untested, nearest first
        tf = p / "tried.md"
        tf.write_text((tf.read_text(errors="replace") if tf.is_file() else "") + "\n## Closed lab investigations (what they learned)\n" + (learned_txt or "(none)\n"))
        (p / "PROMPT.md").write_text((KIT / "prompts" / "lab_problem.md").read_text() if a == problem else template.replace("@ANGLE@", angle_text(a)))
        call = {"codex": f'cx "{p.resolve()}" "{(p / "answer.md").resolve()}" "{(p / "answer.jsonl").resolve()}"',
                "claude": f'CL_ROOT="$PWD" cl "{p.resolve()}" "{(p / "answer.md").resolve()}" "{(p / "answer.json").resolve()}"',
                "fable": f'CL_ROOT="$PWD" CL_MODEL=fable cl "{p.resolve()}" "{(p / "answer.md").resolve()}" "{(p / "answer.json").resolve()}"',
                "gemini": f'CL_ROOT="$PWD" gm "{p.resolve()}" "{(p / "answer.md").resolve()}" "{(p / "answer.json").resolve()}" idea_author'}[m]
        start(["bash", "-c", f"source scripts/kit.sh; {call}"], p, "ideas", e, f"i{n}/{a}")
        started.append(f"{a}={'Codex astra' if m == 'codex' else 'Claude Opus' if m == 'claude' else 'Claude Fable' if m == 'fable' else 'Gemini Neon'}")
    if not only:
        turn_f.write_text(f"{turn + 1}\n")
    log(e, f"ideas i{n} started, blind, input only: {', '.join(started)} -> {base}/<angle>/answer.md; "
           f"note what you take, set aside and why")
    print(f"ideas i{n}: {', '.join(started)}; answers in {base}/<angle>/answer.md (input only: you decide)")
    return 0


def brief() -> list:
    """Two lines of the hourly status (user 12-21: the hourly check reports the state briefly; written by script, no model call):
    the open investigations with their open runs and reviews to answer, and the newest notebook line."""
    closed = closed_exps()
    inv, last = [], (0.0, "")
    for d in sorted(Path("experiments").glob("E-*")):
        if not (d / "log.md").is_file() or d.name in closed:
            continue
        t = (d / "log.md").read_text(errors="replace")
        live = [r for r, x in runs(d).items() if run_state(x)[0] == "live"]
        todo = [v.name for v in sorted((d / "reviews").glob("v*")) if (v / "review.md").is_file() and not (v / "answered.md").is_file()] \
            if (d / "reviews").is_dir() else []
        inv.append(d.name + (f" 실행 {len(live)}" if live else "") + (f" 답할 리뷰 {len(todo)}" if todo else ""))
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


def ended_text(x: dict) -> str:
    """The ENDED line of a run's end row (the same text from reconcile at once and from the hourly check: told once)."""
    t = x.get("end") or time.time()
    m = re.match(r"(E-.+)-(r\d+)$", str(x.get("run_id")))
    both = (f" (a decision rests on it: first `lab.py read {m.group(1)} \"<question>\" --runs {m.group(2)}`, Codex reads it beside you)"
            if m and x.get("status") == "done" and gpus(x) and float(t) >= LAB_READ_SINCE and not by_partner(Path("experiments") / m.group(1)) else "")
    return (f"ENDED {time.strftime('%m-%d %H:%M', time.localtime(float(t)))} {x.get('run_id')} {x.get('status')} rc={x.get('rc')}: "
            f"{'an end was not seen (' + ', '.join(j for j, s in x['slurm'].items() if s == 'GONE') + '): check its outputs' if x.get('slurm') and x.get('status') == 'unknown' else 'read its result and take the next step'}{both}")


def recent_ends(hours: float = 3) -> list:
    """ENDED lines of the runs whose end row is younger than `hours` (end rows are the durable record: a line lost between the row
    and the news comes back at the next hourly check). A submit-only wrapper's end is no run end."""
    out = []
    for f in Path("experiments").glob("E-*/jobs.jsonl"):
        for x in jsonl(f):
            if x.get("event") == "end" and (x.get("status") != "unknown" or x.get("slurm")) and time.time() - float(x.get("end") or 0) < hours * 3600:
                out.append(ended_text(x))
    return sorted(out)


def ended(kind: str, e: str, k: str) -> None:
    """A model call of an investigation has ended (its wrapper runs this): one line to the news. A check owed an answer gives the CHECK line
    the hourly check would give (one identity); an ideas round speaks when its last angle ends."""
    d = exp(e)
    at = time.strftime("%m-%d %H:%M")
    if kind == "check":
        v = verdict(d / "checks" / k)
        owed = [c for c, _ in pending(d)]
        news(f"CHECK {e} {k} {v}: read checks/{k}/check.md whole, then answer it (lab.py answer {e} {k} \"...\" [--learned \"<corrected>\"])" if k in owed and v != "running"
             else f"ENDED {at} check {e} {k} {v}: read checks/{k}/check.md whole; report the finding with this verdict and level")
    elif kind == "read":
        news(f"ENDED {at} read {e} {k}: read reads/{k}/read.md whole beside your own reading; one notebook line says where they differ and what decides it")
    elif kind == "review":
        news(f"ENDED {at} review {e} {k}: read reviews/{k}/review.md whole, then `lab.py answer {e} {k} \"...\"`")
    elif kind == "ideas":
        r, a = k.split("/", 1)
        (d / "ideas" / r / a / "ended").write_text(now() + "\n")
        if all((x / "ended").is_file() for x in (d / "ideas" / r).iterdir() if x.is_dir()):
            got = sum(1 for x in (d / "ideas" / r).glob("*/answer.md") if x.stat().st_size > 200)
            news(f"ENDED {at} ideas {e} {r} ({got} answers): read ideas/{r}/*/answer.md; the notebook says what you take, set aside and why")
    elif kind == "prior":
        f = d / "prior" / k / "answer.md"
        ok = prior_ok(f)
        news(f"ENDED {at} prior {e} {k}: read prior/{k}/answer.md (has published work answered the question?) before the plan; one notebook line says what it changes" if ok
             else f"ENDED {at} prior {e} {k} FAILED (prior/{k}/call.log): `lab.py prior {e}` asks again")


def wrap(cmd: list, kind: str, e: str, k: str) -> list:
    """The call, then its end line (a completion wrapper, not a poller)."""
    me = shlex.quote(str(Path(__file__).resolve()))
    return ["bash", "-c", f'"$@"; rc=$?; {shlex.quote(sys.executable)} {me} ended {kind} {e} {shlex.quote(k)} >/dev/null 2>&1; exit $rc',
            "x", *cmd]


def choose(rid: str, pick: str, why: str, test: str, blockers: dict) -> int:
    """The researcher's one answer to a project review (user 12-21: two sessions of one project chose D1 and D2 for the same review, one
    of them in a file no reader opens): one row in the root decisions.jsonl; a second choice for the same review is refused."""
    f = Path("process/review") / rid / "findings.md"
    if not f.is_file():
        return die(f"no review {rid} (process/review/{rid}/findings.md)")
    import fcntl
    sys.path.insert(0, str(HERE))
    import review
    text = f.read_text(errors="replace")
    ds, ids = set(re.findall(r"^## (D\d+)\b", text, re.M)), set(re.findall(r"^## (B\d+)\b", text, re.M))
    if not why or not test or not (set(re.findall(r"\bD\d+\b", pick)) <= ds and (re.search(r"\bD\d+\b|^both$", pick) and ds
                                                                                   or pick.startswith("own:"))):
        return die(f'lab.py choose {rid} <{" | ".join(sorted(ds)) or "no D id"} | both | "own: ..."> --why "..." --test "<the next decisive '
                   f'test>" [--blocker B1="..."]')
    if ids - set(blockers) or set(blockers) - ids:
        miss = " ".join(f'--blocker {b}="..."' for b in sorted(ids - set(blockers)))
        return die(f"resolve every blocker and only those ({', '.join(sorted(ids)) or 'none'}): {miss}")
    with open("process/decisions.lock", "a") as lk:     # read, check and append as one (two sessions at once)
        fcntl.flock(lk, fcntl.LOCK_EX)
        had = review.rows_answering().get(rid)
        if had:
            return die(f"review {rid} already answered: {json.dumps(had)[:400]}")
        add(Path("decisions.jsonl"), {"review": f"process/review/{rid}", "time": now(), "chosen": pick, "why": why, "test": test,
                                      **({"blockers": blockers} if blockers else {})})
    print(f"review {rid}: {pick} chosen; now tell the user each direction and what you do")
    return 0


def main(a: list) -> int:
    if not a:
        print(__doc__)
        return 1
    c, r = a[0], a[1:]
    def opt(name, default=None):
        if name in r:
            i = r.index(name)
            v = r[i + 1] if i + 1 < len(r) else default
            del r[i:i + 2]
            return v
        return default
    if c == "new" and r:
        g, b = opt("--goal", ""), opt("--budget")
        if not g or b is None:
            return die('lab.py new "<question>" --goal "<charter sentence it serves>" --budget <GPU-h>')
        return new(r[0], g, float(b))
    if c == "log" and len(r) >= 2:
        log(r[0], " ".join(r[1:]))
        return 0
    if c == "budget" and len(r) == 2:
        exp(r[0])
        log(r[0], f"budget -> {float(r[1]):g} GPU-h")
        return 0
    if c == "run" and r and "--" in r:
        i = r.index("--")
        head, cmd = r[:i], r[i + 1:]
        r = head
        g, h, n, on = opt("--gpus", "0"), opt("--hours"), opt("--note", ""), opt("--on", "")
        if h is None or not r:
            return die("lab.py run E-NNNN --gpus N --hours H [--on host:gpu,...] [--note \"<why>\"] -- <cmd...>")
        return run(r[0], int(g), float(h), n, cmd, on)
    if c == "snap" and len(r) == 2:                            # the wrapper of a queued run, never by hand
        return snap(r[0], r[1])
    if c == "result" and len(r) >= 2:
        rk = opt("--run", "")
        return result(r[0], " ".join(r[1:]), rk)
    if c in ("review", "read", "check", "answer") and r and by_partner(exp(r[0])):
        return die(f"{r[0]}: Codex follows it by itself (partner/pN.md: the plan, changed code, ended runs, results, the close); write what you take in the notebook")
    if c == "partner" and len(r) == 1:                  # a run's wrapper, after its end row
        tell_partner(r[0])
        return 0
    if c == "review" and r:
        eff = "medium" if "--medium" in r else "low"
        r = [x for x in r if x != "--medium"]
        if len(r) == 2:
            return review(r[0], r[1], eff)
    if c == "answer" and len(r) >= 3:
        lr = opt("--learned", "")
        return answer(r[0], r[1], " ".join(r[2:]), lr)
    if c == "pending":                                  # the hourly check's act lines (CHECK ...); evidence of a closed one
        for x in closed_exps():                          # whose checks are all settled is released here (the one transition)
            if (Path("experiments") / x).is_dir() and not pending(Path("experiments") / x):
                release(Path("experiments") / x, x)
        for e, ck, v in owed_checks():
            print(owed_text(e, ck, v))
        for d in sorted(Path("experiments").glob("E-*")):   # a worker that died, a call that failed: started again
            tell_partner(d.name)
        return 0
    if c == "read" and r:
        rs = opt("--runs", "")
        return read(r[0], " ".join(r[1:]), rs)
    if c == "check" and len(r) == 2:
        return check(r[0], r[1])
    if c == "close" and len(r) >= 2:
        return close(r[0], " ".join(r[1:]))
    if c == "ideas" and r:
        return ideas(r[0], opt("--angle", "") or "")
    if c == "prior" and len(r) == 1:
        return prior(r[0])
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
        w, ts = opt("--why", ""), opt("--test", "")
        if len(r) >= 2:
            return choose(r[0], " ".join(r[1:]), w or "", ts or "", bl)
    if c == "brief":
        print("\n".join(brief()))
        return 0
    if c == "status":
        return status("--resume" in r)
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
