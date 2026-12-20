#!/usr/bin/env python3
"""Lab mode (user 12-20, on trial in one project): one researcher session owns an investigation from question to scored result; ideas
from other models are input, never a gate; checks sit on results, not on intentions. This script keeps the records and starts runs and
checks; it decides nothing. Run from the project root.

  lab.py switch [--off]          kit.json "mode": "lab" (or back): renders CLAUDE.md from templates/LAB.md (or templates/CLAUDE.md),
                                 the project: fields kept, the old file saved in process/; lists what still runs. Then a fresh session.
  lab.py new "<question>" --goal "<charter sentence it serves>" --budget <GPU-h>   -> experiments/E-NNNN/log.md (prints the id)
  lab.py log E-NNNN "<text>"     one dated line in its notebook (hypothesis, design, result, change of mind, a Fable or consult use)
  lab.py run E-NNNN --gpus N --hours H [--note "<why>"] -- <cmd...>   (argv kept as given; one quoted word = a shell line)
                                 starts the command detached with provenance (code snapshot + sha, git HEAD, command, GPUs, hours) in
                                 experiments/E-NNNN/runs/rK/, a jobs.jsonl line the wait follows, a keep.jsonl row until close; refused
                                 when the reserved GPU-h would pass the budget (`lab.py budget E-NNNN <GPU-h>` raises it, logged).
  lab.py result E-NNNN "<numbers against what>" [--run rK]   every scored outcome, failures too (results.jsonl + notebook)
  lab.py review E-NNNN <step.md> [--medium]   Codex astra (low; medium for a large or irreversible step) reviews a plan, a start or
                                 a decision before it is taken; the researcher answers each point with `lab.py answer E-NNNN vN "<..>"`.
                                 The first GPU run of an investigation opened after LAB_REVIEW_SINCE waits until a review is answered
                                 (user 12-20); nothing waits for agreement.
  lab.py ideas E-NNNN [--angle decision|design|outside]   blind authors, one call each (Codex astra, Claude Opus, Gemini Neon when on
                                 else Claude Fable, rotating over the angles), on a frozen packet (question, results, charter, user words,
                                 facts.md if you wrote one, closed investigations), not the notebook: where gain is possible and how to
                                 take it. Default all three angles; --angle for one. Input only: you decide and log what you take.
  lab.py check E-NNNN <finding.md>  an independent check (Codex astra, read-only): consistent / problem / unclear, with the level it reached
                                 (inspected / recomputed / rerun needed). It blocks nothing; the finding is reported with its level.
  lab.py close E-NNNN "<what was learned>"   outcomes.jsonl row, keep rows released
  lab.py mode                    prints lab or pi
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
KIT = HERE.parent


def mode(root: Path = Path(".")) -> str:
    """'lab' when the project's kit.json says so; anything else (missing, malformed) is the PI process."""
    try:
        d = json.loads((Path(root) / "kit.json").read_text())
    except (OSError, ValueError):
        return "pi"
    return "lab" if isinstance(d, dict) and d.get("mode") == "lab" else "pi"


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


def switch(off: bool) -> int:
    if not Path("CHARTER.md").exists() or not Path("process").is_dir():
        return die("lab.py: run it from the project root (CHARTER.md, process/)")
    sys.path.insert(0, str(HERE))
    from kit_sync import render
    tpl = Path("templates") / ("CLAUDE.md" if off else "LAB.md")
    if not tpl.is_file():
        return die(f"{tpl} missing: run python3 scripts/kit_sync.py first")
    try:
        k = json.loads(Path("kit.json").read_text())
        k = k if isinstance(k, dict) else {}
    except (OSError, ValueError):
        k = {}
    want = "pi" if off else "lab"
    if mode() == want:
        print(f"already in {want} mode")
        return 0
    mine = Path("CLAUDE.md").read_text(encoding="utf-8")
    kitline = re.search(r"Kit:\s*`?([0-9a-f]{7,40})", mine)
    Path(f"process/CLAUDE.{mode()}.md").write_text(mine)
    new = render(tpl.read_text(encoding="utf-8"), mine)
    if kitline:
        new = re.sub(r"(Kit:\s*`?)(\{template commit\}|[0-9a-f]{7,40})", lambda m: m.group(1) + kitline.group(1), new, count=1)
    Path("CLAUDE.md").write_text(new)
    if off:
        k.pop("mode", None)
    else:
        k["mode"] = "lab"
    Path("kit.json").write_text(json.dumps(k, indent=2) + "\n")
    print(f"mode: {want}. CLAUDE.md rendered from {tpl} (the old one: process/CLAUDE.{'lab' if off else 'pi'}.md).")
    live = []
    for f, what in (("process/helpers.txt", "helper"), ("process/calls_running.txt", "call")):
        for ln in (Path(f).read_text().splitlines() if Path(f).exists() else []):
            pid = ln.split()[0].split("@")[0] if ln.split() else ""
            if pid.isdigit() and Path(f"/proc/{pid}").exists():
                live.append(f"  {what}: {ln[:160]}")
    if live:
        print("Still running (they finish on their own; nothing of the old process starts new work):\n" + "\n".join(live))
    print("Start a fresh session now (/clear): the running one still holds the old rules.")
    return 0


def new(q: str, goal: str, budget: float) -> int:
    if not Path("CHARTER.md").exists():
        return die("lab.py: run it from the project root")
    if mode() != "lab":
        return die("lab.py new: this project is not in lab mode (lab.py switch)")
    ns = [int(m.group(1)) for p in Path("experiments").glob("E-*") if (m := re.fullmatch(r"E-(\d+)", p.name))]
    e = f"E-{(max(ns) if ns else 0) + 1:04d}"
    d = Path("experiments") / e
    for s in ("code", "runs"):
        (d / s).mkdir(parents=True, exist_ok=True)
    (d / "log.md").write_text(f"# {e} (lab investigation)\n- Question: {q.strip()}\n- Goal line: {goal.strip()}\n"
                              f"- Budget: {budget:g} GPU-h\n- Opened: {now()}\n\n## Notebook\n")
    print(e)
    print(f"before committing to a design: `lab.py ideas {e}` (blind authors on three angles: where gain is possible, how to take it)", file=sys.stderr)
    return 0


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


_SACCT: dict = {}


def hours_used(x: dict) -> float | None:
    """None while the run lives (no EXIT in its log, or its Slurm job still queued or running: the one liveness test of status, brief
    and the budget). Measured hours of an ended run: its log's START..EXIT, or the Slurm job's elapsed time when longer (a submit
    that does not wait ends at once); None while it runs (12-21: every ended or failed run counted its whole reservation)."""
    f = Path(x.get("log", ""))
    t = f.read_text(errors="replace") if f.is_file() else ""
    a, b = re.search(r"^START (\d+)", t, re.M), re.findall(r"^EXIT -?\d+ (\d+)", t, re.M)
    if not (a and b):
        return None
    h = max(0, int(b[-1]) - int(a.group(1))) / 3600
    if x.get("job_id") and shutil.which("sacct"):
        try:
            j = str(x["job_id"])
            if j not in _SACCT:                                   # once per job and process (status and used() both ask)
                _SACCT[j] = subprocess.run(["sacct", "-n", "-X", "-P", "-o", "ElapsedRaw,State", "-j", j],
                                           capture_output=True, text=True, timeout=5).stdout
            r = _SACCT[j].split()
            el = [int(v.split("|")[0]) for v in r if v.split("|")[0].isdigit()]
            if el and not any(v.split("|")[-1].startswith(("RUNNING", "PENDING")) for v in r):
                h = max(h, max(el) / 3600)
            elif el:
                return None
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return h


def used(d: Path) -> float:
    """GPU-h of every run of the investigation: an ended run its measured hours, a running one its reservation."""
    s = 0.0
    for x in runs(d).values():
        g = float(x.get("gpus") or 0)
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


def run(e: str, gpus: int, hours: float, note: str, cmd: list) -> int:
    d = exp(e)
    if not cmd:
        return die("lab.py run: give the command after --")
    if gpus and unreviewed(d):
        return die(unreviewed(d))
    if gpus and used(d) + gpus * hours > budget_of(d) + 1e-9:
        return die(f"{e}: {round(used(d), 2):g} GPU-h reserved of {budget_of(d):g}; this run adds {gpus * hours:g}. Raise it with "
                   f"`lab.py budget {e} <GPU-h>` (one notebook line says why) or shorten the run")
    k = 1 + max([int(m.group(1)) for r in runs(d) if (m := re.search(r"-r(\d+)$", r))] or [0])
    rid, to = f"{e}-r{k}", d / "runs" / f"r{k}"
    to.mkdir(parents=True, exist_ok=True)
    rev = snapshot(d, to)
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    line = cmd[0] if len(cmd) == 1 else shlex.join(cmd)        # one word = a shell line; several = argv, kept word for word
    (to / "cmd.txt").write_text(line + "\n")
    logf = to / "log.txt"
    sh = f'echo "START $(date +%s)"; {line}; rc=$?; echo "EXIT $rc $(date +%s)"; exit $rc'
    with logf.open("a") as out:
        p = subprocess.Popen(["bash", "-c", sh], stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True)
    time.sleep(1.5)
    job = re.search(r"Submitted batch job (\d+)", logf.read_text(errors="replace"))
    row = {"run_id": rid, "exp": e, "event": "launch", "launched": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "where": "slurm" if job else "local", "host": socket.gethostname().split(".")[0], "pid": p.pid, "gpus": gpus,
           "hours": hours, "log": str(logf), "cmd": line, "code_rev": rev, "git": head, "status": "running", "note": note,
           "eta": time.strftime("%Y-%m-%dT%H:%M", time.localtime(time.time() + hours * 3600))}
    add(d / "jobs.jsonl", row)
    if job:
        add(d / "jobs.jsonl", {"run_id": rid, "event": "submitted", "job_id": job.group(1)})
    add(Path("process/keep.jsonl"), {"path": str(to), "for": f"{e} evidence until it closes", "until": "close", "added": now()})
    log(e, f"run {rid} started ({gpus} GPU x {hours:g} h, code {rev}){': ' + note if note else ''}")
    print(f"{rid} started: pid {p.pid}{', job ' + job.group(1) if job else ''}; log {logf}")
    return 0


def result(e: str, text: str, rk: str) -> int:
    d = exp(e)
    add(d / "results.jsonl", {"t": now(), "run": rk, "result": text.strip()})
    log(e, f"result{' ' + rk if rk else ''}: {text}")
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
    (p / "PROMPT.md").write_text((KIT / "prompts" / "lab_check.md").read_text().replace("@ROOT@", str(Path.cwd().resolve()))
                                 .replace("@EXP@", str((d).resolve())))
    q, out = codex(p, "check.md", "medium", f"lab-check-{e}-c{n}")
    log(e, f"check c{n} started on {f.name} (Codex astra)")
    print(f"check {e}/c{n} started: pid {q.pid}; answer in {out}")
    return 0


def codex(p: Path, name: str, effort: str, label: str):
    out = p / name
    cmd = ["codex", "exec", "-m", "gpt-6.3-astra", "-c", f"model_reasoning_effort={effort}", "--sandbox", "read-only",
           "--skip-git-repo-check", "-C", str(p.resolve()), "--output-last-message", str(out.resolve()),
           "Read PROMPT.md and follow it. For large files grep first and read only the matching lines."]
    if os.environ.get("LAB_CHECK_CMD"):                       # tests: never a real model
        cmd = ["bash", "-c", os.environ["LAB_CHECK_CMD"], "x", str(out.resolve())]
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
    (p / "PROMPT.md").write_text((KIT / "prompts" / "lab_review.md").read_text().replace("@ROOT@", str(Path.cwd().resolve()))
                                 .replace("@EXP@", str(d.resolve())))
    q, out = codex(p, "review.md", effort, f"lab-review-{e}-v{n}")
    log(e, f"review v{n} started on {f.name} (Codex astra {effort})")
    print(f"review {e}/v{n} started: pid {q.pid}; answer in {out}; then `lab.py answer {e} v{n} \"<each point: taken / not, why>\"`")
    return 0


def answer(e: str, v: str, text: str) -> int:
    d = exp(e)
    if not (d / "reviews" / v / "review.md").is_file():
        return die(f"{e}/{v}: no review answer yet (reviews/{v}/review.md)")
    (d / "reviews" / v / "answered.md").write_text(text.strip() + "\n")
    log(e, f"review {v} answered: {text}")
    return 0


def unreviewed(d: Path) -> str:
    """'' when the investigation may start a GPU run; else why not (user 12-20: a start is reviewed by Codex first)."""
    t = (d / "log.md").read_text(errors="replace")
    m = re.search(r"^- Opened: (\d{4}-\d\d-\d\d \d\d:\d\d)", t, re.M)
    if not m or time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M")) < LAB_REVIEW_SINCE:
        return ""
    if any((v / "answered.md").is_file() for v in (d / "reviews").glob("v*")) if (d / "reviews").is_dir() else False:
        return ""
    return (f"{d.name}: its first GPU run waits for a Codex review of the plan, answered: write the plan (question, design, comparison, "
            f"what each result changes, budget) to a file, `lab.py review {d.name} <file>`, then `lab.py answer {d.name} v1 \"...\"`")


def close(e: str, text: str) -> int:
    d = exp(e)
    add(Path("knowledge/outcomes.jsonl"), {"exp": e, "date": now(), "kind": "lab", "learned": text.strip()})
    k = Path("process/keep.jsonl")
    if k.exists():
        rows = jsonl(k)
        for r in rows:
            if str(r.get("path", "")).startswith(str(d) + "/") and "released" not in r:
                r["released"] = f"{now()}, {e} closed"
        k.write_text("".join(json.dumps(r) + "\n" for r in rows))
    log(e, f"closed: {text}")
    return 0


def verdict(c: Path) -> str:
    t = (c / "check.md").read_text(errors="replace") if (c / "check.md").is_file() else ""
    v = re.search(r"^\W*verdict:\s*(\w+)", t, re.M)
    lv = re.search(r"^\W*level:\s*([\w -]+)", t, re.M)
    return f"{v.group(1)} ({lv.group(1).strip()})" if v else ("running" if not t else "no verdict line")


def status(resume: bool = False) -> int:
    closed = {o.get("exp") for o in jsonl(Path("knowledge/outcomes.jsonl"))}
    shown = 0
    for d in sorted(Path("experiments").glob("E-*")):
        if not (d / "log.md").is_file() or d.name in closed:
            continue
        t = (d / "log.md").read_text(errors="replace")
        q = re.search(r"^- Question: (.*)", t, re.M)
        age = (time.time() - (d / "log.md").stat().st_mtime) / 3600
        rs = runs(d)
        live = [r for r, x in rs.items() if x.get("status") in (None, "running", "launched") and hours_used(x) is None]
        cs = [f"{c.name} {verdict(c)}" for c in sorted((d / "checks").glob("c*"))] if (d / "checks").is_dir() else []
        cs += [f"{v.name} {'answered' if (v / 'answered.md').is_file() else 'to answer' if (v / 'review.md').is_file() else 'running'}"
               for v in sorted((d / "reviews").glob("v*"))] if (d / "reviews").is_dir() else []
        print(f"{d.name}: {q.group(1)[:140] if q else '?'}\n  GPU-h {round(used(d), 2):g} of {budget_of(d):g}; last entry {age:.1f} h ago; "
              f"runs {len(rs)} ({len(live)} open: {' '.join(live) or '-'}); results {len(jsonl(d / 'results.jsonl'))}; "
              f"checks / reviews: {'; '.join(cs) or '-'}")
        if resume:                                     # after a compaction: where the researcher stood, from the notebook itself
            for ln in [x for x in t.split("## Notebook", 1)[-1].splitlines() if x.startswith("- ")][-4:]:
                print(f"  {ln[:320]}")
        shown += 1
    if not shown:
        print("no open investigation: `lab.py new \"<question>\" --goal \"<charter sentence>\" --budget <GPU-h>`")
    return 0


ANGLES = ("decision", "design", "outside")


def ideas(e: str, only: str = "") -> int:
    """Blind authors, one per angle (prompts/idea_angles.md), each in its own call (user 12-21: the idea roles back in lab mode, all three
    by default, one when the researcher picks it). Codex astra, Claude Opus and a third (Gemini Neon when kit.json turns it on, else
    Claude Fable) rotate over the angles with each full call (process/lab_ideas_turn). Each reads a frozen packet, not the notebook
    (Codex review 12-21: the notebook anchors them on the researcher's favourite). Input only: nothing selects or votes."""
    d = exp(e)
    if only and only not in ANGLES:
        return die(f"--angle: one of {', '.join(ANGLES)}")
    sys.path.insert(0, str(HERE))
    import idea
    turn_f = Path("process/lab_ideas_turn")
    turn = int(turn_f.read_text().strip() or 0) if turn_f.is_file() else 0
    third = "gemini" if idea.gemini_enabled() else "fable"
    models = ("codex", "claude", third)                     # model k takes angle (turn + k) % 3
    pick = {ANGLES[(turn + k) % 3]: m for k, m in enumerate(models)}
    n = 1 + len(list((d / "ideas").glob("i*"))) if (d / "ideas").is_dir() else 1
    base = d / "ideas" / f"i{n}"
    t = (d / "log.md").read_text(errors="replace")
    q = re.search(r"^- Question: (.*)", t, re.M)
    g = re.search(r"^- Goal line: (.*)", t, re.M)
    res = (d / "results.jsonl").read_text(errors="replace") if (d / "results.jsonl").is_file() else "(none yet)\n"
    learned = "".join(f"- {o['exp']} ({o.get('date', '')}): {o['learned']}\n" for o in jsonl(Path("knowledge/outcomes.jsonl"))
                      if o.get("kind") == "lab" and o.get("learned"))
    template = (KIT / "prompts" / "lab_ideas.md").read_text()
    started = []
    for a in ([only] if only else ANGLES):
        m, p = pick[a], base / a
        p.mkdir(parents=True)
        (p / "question.md").write_text(f"# {e}\n\nQuestion: {q.group(1) if q else '?'}\nGoal sentence: {g.group(1) if g else '?'}\n\n## Scored results\n{res}")
        for src, dst in (("CHARTER.md", "CHARTER.md"), ("process/goal_sources.md", "user_words.md"), (f"{d}/facts.md", "facts.md")):
            if Path(src).is_file():
                (p / dst).write_text(Path(src).read_text(errors="replace"))
        (p / "root.txt").write_text(str(Path.cwd().resolve()) + "\n")
        subprocess.run([sys.executable, str(HERE / "tried.py"), str(p)], capture_output=True, timeout=120)   # failed / rejected / untested, nearest first
        tf = p / "tried.md"
        tf.write_text((tf.read_text(errors="replace") if tf.is_file() else "") + "\n## Closed lab investigations (what they learned)\n" + (learned or "(none)\n"))
        (p / "PROMPT.md").write_text(template.replace("@ANGLE@", idea.angle([a])))
        call = {"codex": f'cx "{p.resolve()}" "{(p / "answer.md").resolve()}" "{(p / "answer.jsonl").resolve()}"',
                "claude": f'CL_ROOT="$PWD" cl "{p.resolve()}" "{(p / "answer.md").resolve()}" "{(p / "answer.json").resolve()}"',
                "fable": f'CL_ROOT="$PWD" CL_MODEL=fable cl "{p.resolve()}" "{(p / "answer.md").resolve()}" "{(p / "answer.json").resolve()}"',
                "gemini": f'CL_ROOT="$PWD" gm "{p.resolve()}" "{(p / "answer.md").resolve()}" "{(p / "answer.json").resolve()}" idea_author'}[m]
        cmd = ["bash", "-c", f"source scripts/kit.sh; {call}"]
        if os.environ.get("LAB_CHECK_CMD"):                   # tests: never a real model
            cmd = ["bash", "-c", os.environ["LAB_CHECK_CMD"], "x", str((p / "answer.md").resolve())]
        with (p / "call.log").open("w") as lf:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=lf, start_new_session=True,
                                    env={**os.environ, "KIT_NO_HOOK": "1"})
        with Path("process/calls_running.txt").open("a") as c:
            c.write(f"{proc.pid} lab-ideas-{e}-i{n}-{a} {(p / 'answer.md')}\n")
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
    closed = {o.get("exp") for o in jsonl(Path("knowledge/outcomes.jsonl"))}
    inv, last = [], (0.0, "")
    for d in sorted(Path("experiments").glob("E-*")):
        if not (d / "log.md").is_file() or d.name in closed:
            continue
        t = (d / "log.md").read_text(errors="replace")
        live = [r for r, x in runs(d).items() if x.get("status") in (None, "running", "launched") and hours_used(x) is None]
        todo = [v.name for v in sorted((d / "reviews").glob("v*")) if (v / "review.md").is_file() and not (v / "answered.md").is_file()] \
            if (d / "reviews").is_dir() else []
        inv.append(d.name + (f" 실행 {len(live)}" if live else "") + (f" 답할 리뷰 {len(todo)}" if todo else ""))
        m = (d / "log.md").stat().st_mtime
        nb = [x for x in t.split("## Notebook", 1)[-1].splitlines() if x.startswith("- ")]
        if nb and m > last[0]:
            last = (m, f"{d.name} {nb[-1][2:].strip()}")
    out = [f"조사 {len(inv)}개: " + ", ".join(inv) if inv else "열린 조사 없음"]
    if last[1]:
        out.append(f"최근 ({time.strftime('%H:%M', time.localtime(last[0]))}): {last[1][:200]}")
    return out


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
    if c == "switch":
        return switch("--off" in r)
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
        g, h, n = opt("--gpus", "0"), opt("--hours"), opt("--note", "")
        if h is None or not r:
            return die("lab.py run E-NNNN --gpus N --hours H [--note \"<why>\"] -- <cmd...>")
        return run(r[0], int(g), float(h), n, cmd)
    if c == "result" and len(r) >= 2:
        rk = opt("--run", "")
        return result(r[0], " ".join(r[1:]), rk)
    if c == "review" and r:
        eff = "medium" if "--medium" in r else "low"
        r = [x for x in r if x != "--medium"]
        if len(r) == 2:
            return review(r[0], r[1], eff)
    if c == "answer" and len(r) >= 3:
        return answer(r[0], r[1], " ".join(r[2:]))
    if c == "check" and len(r) == 2:
        return check(r[0], r[1])
    if c == "close" and len(r) >= 2:
        return close(r[0], " ".join(r[1:]))
    if c == "ideas" and r:
        return ideas(r[0], opt("--angle", "") or "")
    if c == "brief":
        print("\n".join(brief()))
        return 0
    if c == "status":
        return status("--resume" in r)
    if c == "mode":
        print(mode())
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
