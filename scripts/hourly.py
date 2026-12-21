#!/usr/bin/env python3
"""The project's check (no decision, no side effect beyond what the collectors already do). There is no fixed PI check any more (user
12-20): the wait runs `--new` every hour and wakes the PI only on a line that needs an act; the full block is for when the PI or the user wants it.

  python3 scripts/hourly.py --new  only what needs an act and was not shown in the last 12 h: watch.py runs it every hour and wakes the PI on it
  python3 scripts/hourly.py --maint  the same where no wait runs it (scripts/wake.py from cron), plus commit / push and tidy; wakes nobody
  python3 scripts/hourly.py --scratch  the run-host scratch sweep (every check starts it detached; sites.md `- Run scratch:` lines)
  python3 scripts/hourly.py        every fact in one block (on demand: the user asks for the state, or a wake.py recovery turn)

Runs the existing collectors, each with a timeout, and prints one labelled section per part, so the PI reads the
whole check in one call and then acts (PROCESS.md "Regular check"; user 12-15: every PI call re-reads its whole
context, and checks took 6-18 calls). A part that fails or times out prints `UNKNOWN` with the reason: a missing
fact is never shown as a healthy one. One side effect: it runs this site's own cleanup script (process/site_cleanup.
<site>.sh, else process/site_cleanup.sh; the project's list of its temporary files, caches and closed experiments'
copies; user 12-15: every check deletes temp files), printing what was freed. The kit updates itself here too
(kit_sync.py --auto). Other maintenance (history.py, commit / push, dtidy) stays the PI's own explicit command.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RULES_SINCE = 1797508800.0           # 2026-12-17 21:00 KST: later probe briefs name a Basis
DECISION_CODEX_SINCE = 1797526800.0  # 2026-12-18 02:00 KST: decisions.jsonl rows name their codex source
MAXL = 25            # lines per part: the block stays small in the PI context


def run(label: str, cmd: list, timeout: int) -> str:
    t = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + (r.stderr if r.returncode else "")).strip()
        state = "" if r.returncode == 0 else f" rc {r.returncode}"
        if r.returncode and not out:
            out = "UNKNOWN: failed with no output"
    except subprocess.TimeoutExpired:
        out, state = f"UNKNOWN: timed out after {timeout} s", " timeout"
    except OSError as e:
        out, state = f"UNKNOWN: {e}", " error"
    print(f"=== {label} ({time.time() - t:.0f} s{state}) ===")
    lines = (out or "(nothing)").splitlines()
    print("\n".join(lines[:MAXL]) + (f"\n... {len(lines) - MAXL} more lines: run `{' '.join(cmd[1:] if cmd[0] == sys.executable else cmd)}`"
                                    if len(lines) > MAXL else ""))
    return out


def section(path: str, names: tuple) -> str:
    p = Path(path)
    if not p.exists():
        return f"UNKNOWN: no {path}"
    text = p.read_text(errors="replace")
    out = []
    for n in names:
        m = re.search(rf"^## {n}\b.*?(?=^## |\Z)", text, re.M | re.S)
        out.append(m.group(0).rstrip() if m else f"## {n}: missing")
    return "\n".join(out)


def cleanup_script() -> str:
    """This site's cleanup script: site_cleanup.<block name>.sh, site_cleanup.<host>.sh, else site_cleanup.sh."""
    names = []
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("kit_sites", HERE / "sites.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        k, _ = m.mine()
        names = ([k[0]] if k and k[0] != "CLAUDE.md" else []) + [m.name()]
    except Exception:                                  # noqa: BLE001
        pass
    for f in [f"process/site_cleanup.{n}.sh" for n in names] + ["process/site_cleanup.sh"]:
        if Path(f).exists():
            return f
    return ""


SCRATCH_LIST = r'''
for g in "$@"; do for p in $g; do [ -e "$p" ] || continue
  r=$(find "$p" -mmin -1440 -print -quit 2>/dev/null); k=$(du -sk "$p" 2>/dev/null | cut -f1)
  printf '%s\t%s\t%s\n' "$p" "${r:+recent}" "${k:-0}"; done; done
'''


def scratch_start() -> str:
    """The sweep runs on its own, never inside the check's time (12-21: subset's first sweep over 38 folders on gs11 hit the check's
    380 s and was cut); one at a time (process/scratch.lock, taken by the sweep); returns the last finished sweep's lines."""
    f = Path("process/scratch.txt")
    try:
        block = __import__("sites").mine()[1] or []
    except Exception:                                  # noqa: BLE001
        block = []
    if any(re.match(r"^\s*-\s*Run scratch:", ln) for ln in block):
        subprocess.Popen([sys.executable, str(HERE / "hourly.py"), "--scratch"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    return f.read_text(errors="replace") if f.is_file() else ""


def scratch() -> int:
    """Run-host scratch (user 12-21: the hourly check removes temporary files where the runs are too; since cron on the login node owns
    the check, gs14 /SSD filled to 98 %). Each `- Run scratch: <route> :: <glob>...` line of this site's block in process/sites.md
    (route: the command that reaches the host or container, e.g. `ssh gs14 docker exec -i box`; each glob names E-* folders) is
    listed there; a folder is removed only when its investigation is closed with no check owed, no run of any investigation is live
    or names it, process/keep.jsonl does not keep it, nothing under it changed in 24 h and unused.py finds it unused there. Fails
    closed: an unreachable host or an unknown folder stays. One line per route: removed, freed, kept."""
    import shlex
    sys.path.insert(0, str(HERE))
    import lab
    import sites
    import fcntl
    _, block = sites.mine()
    decl = [m.group(1) for ln in block or [] if (m := re.match(r"^\s*-\s*Run scratch:\s*(.+?)\s*$", ln))]
    if not decl or lab.mode() != "lab":
        return 0
    lock = open("process/scratch.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return 0                                       # a sweep still runs
    report = []
    print = lambda s: report.append(s)                 # noqa: A001  the result goes to process/scratch.txt
    closed = lab.closed_exps()
    names = []                                         # paths named by a live run of any investigation, or kept
    for d in Path("experiments").glob("E-*"):
        for x in lab.runs(d).values():
            if lab.run_state(x)[0] != "ended":
                names += [str(x.get(k, "")) for k in ("cmd", "log", "end_file")]
    names += [str(r.get("path", "")) for r in lab.jsonl(Path("process/keep.jsonl")) if "released" not in r]
    for spec in decl:
        route, _, globs = spec.partition("::")
        route, globs = route.strip(), globs.split()
        if not route or not globs:
            print(f"run scratch: unreadable line `{spec}` (`<route> :: <glob>...`)")
            continue
        try:
            r = subprocess.run(shlex.split(route) + ["bash -s -- " + " ".join(shlex.quote(g) for g in globs)], input=SCRATCH_LIST,
                               capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.TimeoutExpired) as e:
            print(f"run scratch {route}: not reached ({type(e).__name__}); nothing removed")
            continue
        if r.returncode:
            print(f"run scratch {route}: not reached (rc {r.returncode} {r.stderr.strip()[:120]}); nothing removed")
            continue
        go, kept, kb = [], {}, 0
        for ln in r.stdout.splitlines():
            path, recent, size = (ln.split("\t") + ["", "", "0"])[:3]
            m = re.match(r"(E-\d+)", Path(path).name)
            e = m.group(1) if m else ""
            why = ("not an investigation" if not e else "open" if e not in closed
                   else "check owed" if (Path("experiments") / e).is_dir() and lab.pending(Path("experiments") / e)
                   else "named by a live run or kept" if any(n and (path in n or n.rstrip("/") in path) for n in names if len(n) > 8)
                   else "changed in 24 h" if recent else "")
            if why:
                kept[why] = kept.get(why, 0) + 1
            else:
                go.append((path, int(size) if size.isdigit() else 0))
        removed = 0
        if go:                                         # one in-use check and one remove for all of them
            u = subprocess.run([sys.executable, str(HERE / "unused.py"), "--ssh", route, *[x for x, _ in go]], capture_output=True,
                               text=True, timeout=300 + 60 * len(go))
            busy = set(re.findall(r"^in use: (\S+)", u.stdout, re.M))
            if u.returncode and not busy or "check failed" in u.stdout:
                busy = {x for x, _ in go}
            free = [(x, s) for x, s in go if x.rstrip("/") not in busy]
            if len(free) < len(go):
                kept["in use there"] = len(go) - len(free)
            if free:
                d = subprocess.run(shlex.split(route) + ["rm -rf -- " + " ".join(shlex.quote(x) for x, _ in free)], capture_output=True,
                                   text=True, timeout=3600)
                if d.returncode:
                    kept["remove failed (rc %d)" % d.returncode] = len(free)
                else:
                    removed, kb = len(free), sum(s for _, s in free)
        print(f"run scratch {route}: {removed} removed, {kb / 1048576:.1f} GB freed; kept "
              + (", ".join(f"{n} {w}" for w, n in sorted(kept.items())) or "none"))
    Path("process/scratch.tmp").write_text(f"{time.strftime('%Y-%m-%d %H:%M')}\n" + "".join(x + "\n" for x in report))
    os.replace("process/scratch.tmp", "process/scratch.txt")
    return 0


PLAN_SINCE = 1797620400.0            # 2026-12-19 04:00 KST: every start names its plan step (kit.sh PLAN_SINCE)
GENERAL_SINCE = "2026-12-17"   # rows and digests dated before this commit are not checked (not retroactive)
GENERAL = re.compile(r"\b(does not|doesn't|do not|cannot|can't|never) (change|reorder|affect|matter|help|depend|work|"
                     r"improve|move)\b|\bno (effect|influence|role)\b|\bsuffices?\b|\bis sufficient\b|"
                     r"\bis optimal\b|\bis what the data support\b", re.I)
SCOPED = re.compile(r"\bdrv-\d+|\bscope:|measured (on|in) .{0,60}only|not (proven|shown|a proof|results)|open until|superseding|correction", re.I)


def unscoped_general() -> list:
    """Sentences in decisions.jsonl rows, process/findings.md digests (both dated >= GENERAL_SINCE) and RESEARCH.md
    that state a general effect (or its absence) with no derivation id or scope (PROCESS.md "General statements";
    issue 261217-1101-subset-888d). A list for the PI; decides nothing."""
    texts = []
    for ln in (Path("decisions.jsonl").read_text(errors="replace").splitlines() if Path("decisions.jsonl").exists() else []):
        try:
            r = __import__("json").loads(ln)
        except ValueError:
            continue
        if isinstance(r, dict) and str(r.get("date", "")) >= GENERAL_SINCE and not r.get("superseded_by"):
            texts += [(f"decisions {r.get('id', '?')}", str(v)) for v in r.values() if isinstance(v, str)]
    f = Path("process/findings.md")
    if f.exists():
        for blk in re.split(r"(?m)^## ", f.read_text(errors="replace"))[1:]:
            d = re.search(r"\d{4}-\d{2}-\d{2}", blk.splitlines()[0])
            if d and d.group() >= GENERAL_SINCE:
                texts.append((f"findings {blk.splitlines()[0].strip()}", blk))
    if Path("RESEARCH.md").exists():
        texts.append(("RESEARCH.md", Path("RESEARCH.md").read_text(errors="replace")))
    out = []
    for where, t in texts:
        for sent in re.split(r"(?<=[.;!?])\s+|\n", t):
            if GENERAL.search(sent) and not SCOPED.search(sent):
                out.append(f"- {where}: {sent.strip()[:200]}")
    return out


def consult(hours: float = 24) -> str:
    """Where Codex took part in the choices of the last <hours> (12-17, user: the PI chose most next steps alone; 375
    probes, 1 decision review in three days): probe results, readings, later probe briefs by their Basis line, agreed
    plans, starts with a Plan step line, user-request co-proposals. Counts files; decides nothing."""
    cut = time.time() - hours * 3600
    new = lambda fs: [f for f in fs if f.stat().st_mtime >= cut]
    rules = max(cut, RULES_SINCE)          # briefs and decision rows count only from when their rules held
    since = lambda fs: [f for f in fs if f.stat().st_mtime >= rules]
    res = new(Path("experiments").glob("E-*/results/probes/p*.md"))
    briefs = [b for b in since(Path("experiments").glob("E-*/calls/exec_p*.PROMPT.md")) if b.name != "exec_p1.PROMPT.md"]
    kinds = {"reading": 0, "committed": 0, "review": 0, "retry": 0, "none": 0}
    for b in briefs:
        m = re.search(r"^\W*Basis:\s*(reading|committed|review|retry)\b", b.read_text(errors="replace"), re.M)
        kinds[m.group(1) if m else "none"] += 1
    reads = new(Path("process/readings").glob("*/reading.md"))
    plans = new(Path("process/plans").glob("*/plan.md"))
    step = lambda f: f.exists() and re.search(r"(?m)^\W*Plan step:\s*\S", f.read_text(errors="replace"))
    batches = [d for d in Path("scouts").glob("*") if d.is_dir() and d.stat().st_mtime >= cut and "-req-" not in d.name]
    planned = max(cut, PLAN_SINCE)          # starts under the plan rule: probe briefs (not retries), derivations, batches
    starts = [f for g in ("experiments/E-*/calls/exec_p*.PROMPT.md", "process/derivations/*/task.md", "scouts/*/areas.md")
              for f in Path(".").glob(g) if f.stat().st_mtime >= planned and "-req-" not in f.parent.name
              and not re.search(r"(?m)^\W*Basis:\s*retry\b", f.read_text(errors="replace"))]
    unplanned = [str(f) for f in starts if not step(f)]
    req = [d for d in Path("scouts").glob("*-req-*") if d.is_dir() and d.stat().st_mtime >= cut]
    alone = kinds["none"]
    consults = new(Path("process/consults").glob("*/answer.md"))
    day = time.strftime("%Y-%m-%d", time.localtime(max(cut, DECISION_CODEX_SINCE)))
    rows = []
    try:
        for ln in Path("decisions.jsonl").read_text(errors="replace").splitlines():
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            when = str(r.get("t") or r.get("date") or "")[:10]
            if when >= day:
                rows.append(r)
    except OSError:
        pass
    nocodex = [str(r.get("id", "?")) for r in rows if not any(k in r for k in ("codex", "codex_review"))]
    return (f"probe results {len(res)}; Codex readings {len(reads)}; later probe briefs {len(briefs)} by basis: reading "
            f"{kinds['reading']}, committed {kinds['committed']}, review {kinds['review']}, retry {kinds['retry']}, none "
            f"{alone}\nplans agreed {len(plans)}; starts since the plan rule {len(starts)}, without a plan step {len(unplanned)}; scout batches {len(batches)}; "
            f"user-request co-proposals {len(req)}; question consults {len(consults)}; decisions.jsonl rows since {day}: "
            f"{len(rows)}, with no codex source {len(nocodex)}"
            + (f"\nPI ALONE: {alone} probe briefs name no basis" if alone else "")
            + (f"\nPI ALONE: starts without a plan step: {', '.join(unplanned[:6])}" if unplanned else "")
            + (f"\nPI ALONE: decisions {', '.join(nocodex[:8])} name no codex source (PROCESS.md 'Joint plan')"
               if nocodex else ""))


def resume_runs() -> str:
    """The last Resume hook runs for this project (12-17: most compactions of 3 projects showed no Resume): a fact for
    the PI, who after a compaction with no '# Resume' block above runs `bash hooks/session-start.sh .` itself."""
    import os
    f = Path(os.environ.get("KIT_WAKE_DIR") or Path.home() / ".cache" / "rloop" / "wake") / "hook.log"
    here = str(Path.cwd().resolve())
    try:
        rows = [ln for ln in f.read_text(errors="replace").splitlines() if ln.split("\t")[2:3] == [here]]
    except OSError:
        rows = []
    return "\n".join(rows[-3:]) or "none logged for this project (the hook did not run here since the kit logged it)"


NEEDS_ACT = re.compile(r"^(BLOCKED|NOVELTY DUE|NO GPU PROBE|GPU PROBE FAILED|FOLLOW-UP|RESULT .*(OVERDUE|no eta)|TIDY:|PLAN DUE|THEORY STOP|ASK THE USER"
                       r"|STRATEGY REVIEW due|UNASSESSED|FINDINGS DIGEST due)")


def unseen(lines: list, most: int = 999) -> list:
    """The lines not shown in the last 12 h; the first `most` are marked shown now."""
    f = Path("process/check_seen.json")
    try:
        seen = dict(json.loads(f.read_text()))
    except (OSError, ValueError, TypeError):
        seen = {}
    key = lambda ln: re.sub(r"[\d.]+ ?(h|min|%|G|GB|GiB)(?!\w)", "#", ln)
    news = [ln for ln in lines if time.time() - seen.get(key(ln), 0) > 12 * 3600]
    seen = {k: t for k, t in seen.items() if time.time() - t < 12 * 3600}
    seen.update({key(ln): time.time() for ln in news[:most]})
    if f.parent.is_dir():
        f.write_text(json.dumps(seen) + "\n")
    return news


def idle_line() -> list:
    """Lab: open investigations and nothing of theirs runs or is called for an hour -> one IDLE line, the same text for the whole idle
    episode (told once); a launch drops it (lab.run). 12-21: two projects sat 3 h with ended runs unread and GPUs free."""
    sys.path.insert(0, str(HERE))
    import lab
    closed = lab.closed_exps()
    opened = [d for d in sorted(Path("experiments").glob("E-*")) if d.name not in closed and (d / "log.md").is_file()
              and "(lab investigation)" in (d / "log.md").read_text(errors="replace")[:200]]
    if not opened:
        return []
    if any(lab.run_state(x)[0] == "live" for d in opened for x in lab.runs(d).values()):
        return []
    calls = Path("process/calls_running.txt").read_text(errors="replace") if Path("process/calls_running.txt").is_file() else ""
    if any((k := ln.split()[0].split("@")[0]).isdigit() and lab.alive(k) for ln in calls.splitlines() if ln.split()):
        return []
    marks = [f.stat().st_mtime for d in opened for pat in ("jobs.jsonl", "checks/*/check.md", "reviews/*/review.md", "ideas/*/*/answer.md")
             for f in d.glob(pat)]
    since = max(marks or [max((d / "log.md").stat().st_mtime for d in opened)])
    if time.time() - since < 3600:
        return []
    return [f"IDLE since {time.strftime('%m-%d %H:%M', time.localtime(since))}: open {', '.join(d.name for d in opened)}; nothing of "
            f"theirs runs or is called: start the next step, or write in the notebook what it waits for"]


MAINT_FAIL = re.compile(r"^(maint: (.+?) failed|(PUSH|COMMIT|GIT) FAILED|run scratch (\S+).*not reached|review inputs not read)")


def lasting(found: list) -> list:
    """A maintenance failure is retried by the next hourly check and wakes nobody (12-21: researchers spent turns rerunning the check
    for inbox and git timeouts); one that lasts 6 h becomes one MAINT act line (its since-time fixed: told once). Kept in
    process/maint_fail.json, cleared when the failure is gone."""
    f = Path("process/maint_fail.json")
    try:
        old = json.loads(f.read_text()) if f.is_file() else {}
    except ValueError:
        old = {}
    keys = {}
    for ln in found:
        m = MAINT_FAIL.match(ln)
        if m:
            keys[m.group(2) or m.group(3) or m.group(4) or m.group(1)] = ln
    now_ = {k: old.get(k, time.time()) for k in keys}
    try:
        f.write_text(json.dumps(now_) + "\n")
    except OSError:
        pass
    return [f"MAINT {k} failing since {time.strftime('%m-%d %H:%M', time.localtime(s))}: {keys[k][:200]}"
            for k, s in now_.items() if time.time() - s >= 6 * 3600]


def new_only(maint: bool = False) -> int:
    """Every hour from the wait (the only scheduled check, user 12-20): the kit update, the site's cleanup and the collectors a wait does not
    read by itself; prints the lines that need an act and were not shown in the last 12 h (process/check_seen.json; an outstanding one comes
    back after 12 h). A number that only grows (hours overdue) does not make a line new. Each part has its own timeout; one that fails says so."""
    py, lines, t0 = sys.executable, [], time.time()
    left = lambda: max(20, int(380 - (time.time() - t0)))           # the wait gives this check 420 s
    def part(name, cmd, timeout):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=min(timeout, left()))
            return r.stdout
        except (OSError, subprocess.TimeoutExpired) as e:
            lines.append(f"maint: {name} failed ({type(e).__name__}), retried next hour")   # no act (12-21): MAINT only if it lasts
            return ""
    if not maint:                                                    # --maint: scripts/wake.py ran kit_sync just before
        part("kit update", [py, str(HERE / "kit_sync.py"), "--auto"], 120)
    todo = Path("process/kit_todo.md")
    t = todo.read_text(errors="replace").strip() if todo.exists() else ""
    if t:
        lines.append(f"KIT TO DO: {t.splitlines()[0][:200]} (process/kit_todo.md: do it, then delete its line)")
    cl = cleanup_script()
    if cl and "unused.py" in Path(cl).read_text(errors="replace"):
        part("cleanup", ["bash", cl], 120)
    elif cl:
        lines.append(f"CLEANUP NOT RUN: {cl} deletes without scripts/unused.py")
    else:
        lines.append("NO CLEANUP SCRIPT: write process/site_cleanup.sh from the template's templates/site_cleanup.example.sh")
    lines += [ln for ln in scratch_start().splitlines() if "not reached" in ln or "unreadable" in ln or "failed" in ln]
    part("run ends (watch.py --reconcile: the one writer of end rows)", [py, str(HERE / "watch.py"), "--reconcile"], 120)
    out = part("GPU checker and lanes", [py, str(HERE / "watch.py"), "--lanes"], 150)
    lines += [ln for ln in out.splitlines() if NEEDS_ACT.search(ln)]
    gpu = gpu_line(out)
    try:
        import shutil
        u = shutil.disk_usage(".")
        if u.used / u.total > 0.9:
            lines.insert(0, f"storage over 90 % at {Path.cwd()}: handle it before anything else starts")
    except OSError:
        pass
    sys.path.insert(0, str(HERE))
    import lab
    out = part("research review", [py, str(HERE / "review.py"), "tick"], 240) + part("reviews owed", [py, str(HERE / "review.py"), "owed"], 30)
    now_ = [ln for ln in out.splitlines() if ln.startswith("REVIEW NOW")]
    lines = now_ + lines + [ln for ln in out.splitlines() if ln.startswith("REVIEW ") and not ln.startswith("REVIEW NOW")]
    out = part("inbox", [py, str(HERE / "issue.py"), "list"], 60) if not __import__("os").environ.get("KIT_NO_INBOX") else ""
    lines += [f"INBOX {ln}" for ln in out.splitlines() if ln.strip()]
    if lab.mode() != "lab":                                          # the PI process's own audit; lab has no plan steps
        lines += [ln for ln in consult().splitlines() if ln.startswith("PI ALONE")]
    else:                                                            # lab: checks owed an answer, open or closed investigations
        lines += [ln for ln in part("checks owed", [py, str(HERE / "lab.py"), "pending"], 60).splitlines() if ln.startswith("CHECK ")]
        lines += lab.recent_ends(3) + idle_line()
    if maint:
        return maintain(lines, gpu)
    news = unseen(lines, 12)
    print("\n".join(news[:12]) + (f"\n... {len(news) - 12} more: python3 scripts/hourly.py" if len(news) > 12 else ""), end="")
    return 0


def gpu_line(probe: str) -> str:
    """The GPU part of the hourly status, from the probe the check already ran (watch.py --lanes; templates/site_status.example.sh):
    per server or queue the lanes seen busy / idle, a queue's `(k of n)`; what the probe does not report is said, never guessed."""
    per = {}
    for ln in probe.splitlines():
        m = re.match(r"(busy|idle) (\S+)(.*)", ln.strip())
        if not m:
            continue
        k, lane, rest = m.groups()
        g = lane if lane.startswith("shared:") else lane.rsplit(":", 1)[0]
        q = re.search(r"\((\d+) of (\d+)\)", rest)
        b, i, h = per.get(g, (0, 0, 0))
        stuck = k == "idle" and re.search(r"memory held|hung", rest) is not None
        per[g] = (int(q.group(1)), int(q.group(2)) - int(q.group(1)), 0) if q else (b + (k == "busy"), i + (k == "idle" and not stuck), h + stuck)
    if not per:
        return "GPU: 측정 없음 (프로브가 빈/사용 줄을 내지 않음)"
    return "GPU: " + ", ".join(f"{g}{f' 사용 {b}' if b or g.startswith('shared:') else ''} 빔 {i}{f' 멈춤? {h}' if h else ''}"
                               for g, (b, i, h) in sorted(per.items()))


def maintain(lines: list, gpu: str = "") -> int:
    """`--maint`: the hourly check, run by scripts/wake.py from cron for every registered project, watched or not (its only owner; user 12-20:
    lab researchers never ran watch.py, so the check inside the wait never ran: no kit from 16:05, records uncommitted). Wakes nobody.
    Besides new_only's parts: the records are committed and pushed (not while git is busy or the researcher has staged changes), a
    `TIDY: ... dtidy` / `mtidy` line starts that tidy (at most once in 6 h each), and what needs an act goes to process/check_news.txt,
    which the next wait (watch.py) and the Resume show."""
    out = []
    g = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True, timeout=100)
    own = ["process/maint.lock", "process/reconcile.lock", "process/news.lock", "process/decisions.lock", "process/maint_fail.json",
           "process/owner.json", "process/scratch.lock", "process/scratch.txt", "process/scratch.tmp", "process/maint_stamp", "process/check_news.txt", "process/status.txt"]
    try:
        if g("rev-parse", "--git-dir").returncode == 0:
            gd = g("rev-parse", "--git-dir").stdout.strip()
            if any(Path(gd, x).exists() for x in ("index.lock", "MERGE_HEAD", "rebase-merge", "rebase-apply", "CHERRY_PICK_HEAD")):
                out.append("records not committed this hour: git is busy (lock, merge or rebase)")
            elif g("diff", "--cached", "--quiet").returncode:
                out.append("records not committed this hour: changes are staged (the researcher's own commit in progress)")
            else:
                g("add", "-A", ".")
                for f in own:
                    g("reset", "-q", "--", f)
                if g("diff", "--cached", "--quiet").returncode:
                    c = g("commit", "-qm", f"records {time.strftime('%Y-%m-%d %H:%M')} (hourly)")
                    out.append("records committed" if c.returncode == 0 else f"COMMIT FAILED: {(c.stderr or c.stdout).strip()[:200]}")
            if g("rev-list", "--count", "@{u}..HEAD").stdout.strip() not in ("", "0"):
                p = g("push", "-q")
                out.append("pushed" if p.returncode == 0 else f"PUSH FAILED: {(p.stderr or p.stdout).strip()[:200]}")
    except (OSError, subprocess.TimeoutExpired) as e:
        out.append(f"GIT FAILED ({type(e).__name__})")
    for name, rec in (("dtidy", "directives"), ("mtidy", "memory")):
        st = Path(f"process/tidy/{rec}/started")
        if any(ln.startswith("TIDY:") and ln.rstrip().endswith(name) for ln in lines) and \
                (not st.exists() or time.time() - st.stat().st_mtime > 6 * 3600):          # _tidy also skips an input whose tidy failed
            st.parent.mkdir(parents=True, exist_ok=True)
            st.touch()
            subprocess.Popen(["bash", "-c", f"source scripts/kit.sh; {name}"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
            out.append(f"{name} started")
    if not __import__("os").environ.get("KIT_NO_INBOX"):     # the template analysts' points, shown at once (also checked by the next review)
        try:
            r = subprocess.run([sys.executable, str(HERE / "issue.py"), "inputs"], capture_output=True, text=True, timeout=120)
            for i in (json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else []):
                if isinstance(i, dict) and i.get("id"):
                    lines.append(f"REVIEW INPUT {i['id']}: {str(i.get('title', ''))[:150]} (python3 scripts/issue.py show {i['id']}; advisory, the next review checks it)")
        except (OSError, ValueError, subprocess.TimeoutExpired):
            out.append("review inputs not read (inbox unreachable)")
    sys.path.insert(0, str(HERE))
    import lab as _lab
    lab = _lab.mode() == "lab"
    act, seen, done = [], set(), []
    for ln in lines:            # what needs an act, once each, reviews first (12-21: the Resume cut the news at 1200 chars; three equal
        if ln in seen or (ln.startswith("TIDY:") and ln.rstrip().endswith(("dtidy", "mtidy"))):
            continue            # TIDY lines and closed INBOX rows pushed the review inputs past it
        seen.add(ln)
        if re.match(r"INBOX \S+ \[[^]]*fixed\]", ln):
            done.append(ln.split()[1])
            continue
        act.append(ln)
    if done:
        act.append(f"INBOX fixed, to close after adopting: {' '.join(done)} (python3 scripts/issue.py done <id> --note ...)")
    act += lasting(act + out)
    Path("process").mkdir(exist_ok=True)
    import fcntl
    with open("process/news.lock", "a") as lk:                   # one writer at a time (lab.news, review merges)
        fcntl.flock(lk, fcntl.LOCK_EX)
        f = Path("process/check_news.txt")
        cut = time.time() - 3 * 3600                             # a call's ENDED line (no record to derive it from) stays 3 h
        for ln in (f.read_text(errors="replace").splitlines()[1:] if f.is_file() else []):
            m = re.match(r"ENDED (\d\d-\d\d \d\d:\d\d) ", ln)
            if m and ln not in act and time.mktime(time.strptime(f"{time.strftime('%Y')}-{m.group(1)}", "%Y-%m-%d %H:%M")) > cut:
                act.append(ln)
        order = ("REVIEW", "CHECK ", "ENDED", "IDLE", "MAINT")
        act.sort(key=lambda x: next((i for i, k in enumerate(order) if x.startswith(k)), len(order)))
        tmp = Path(f"process/check_news.txt.tmp{os.getpid()}")   # whole or nothing: hooks/status-hook.py reads it at any tool call
        tmp.write_text(f"{time.strftime('%Y-%m-%d %H:%M')} hourly check\n" + "".join(ln + "\n" for ln in act + out))
        os.replace(tmp, f)
    if lab:                     # the hourly status (user 12-21), by script: a hook shows it in the open session (no model turn)
        try:
            b = subprocess.run([sys.executable, str(HERE / "lab.py"), "brief"], capture_output=True, text=True, timeout=60).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            b = "lab.py brief failed"
        n = {k: sum(1 for x in act if x.startswith(k) and (k != "REVIEW " or not x.startswith(("REVIEW INPUT", "REVIEW FAILED"))))
             for k in ("REVIEW INPUT", "REVIEW ", "REVIEW FAILED")}
        n["CHECK "] = sum(1 for x in act if x.startswith("CHECK "))
        todo = [f"{t} {n[k]}" for k, t in (("REVIEW ", "답할 리뷰"), ("CHECK ", "답할 검증"), ("REVIEW INPUT", "리뷰 입력"),
                                          ("REVIEW FAILED", "실패한 리뷰")) if n[k]]
        todo += [f"실패 {sum(1 for x in act + out if 'FAIL' in x and not x.startswith('REVIEW'))}"] if any('FAIL' in x and not x.startswith('REVIEW') for x in act + out) else []
        tmp = Path("process/status.txt.tmp")
        tmp.write_text(f"[{time.strftime('%H:%M')} 매시 점검] {b}\n{gpu or 'GPU: 측정 없음'}\n할 일: {', '.join(todo) or '없음'} (process/check_news.txt)\n")
        tmp.replace("process/status.txt")
    print("\n".join(act + out))
    return 0


def main() -> int:
    if not Path("CHARTER.md").exists():
        print("hourly.py: run it from the project root (no CHARTER.md here)")
        return 1
    if "--scratch" in sys.argv[1:]:
        sys.exit(scratch())
    if "--maint" in sys.argv[1:]:
        return new_only(maint=True)
    if "--new" in sys.argv[1:]:
        return new_only()
    py = sys.executable
    run("kit (kit_sync.py --auto)", [py, str(HERE / "kit_sync.py"), "--auto"], 240)
    todo = Path("process/kit_todo.md")
    if todo.exists() and todo.read_text(errors="replace").strip():
        print("=== KIT TO DO (do it in this check, then delete its line in process/kit_todo.md) ===\n" + todo.read_text(errors="replace").strip())
    shown = run("GPU checker, CHECKERS, results, follow-ups (watch.py --lanes)", [py, str(HERE / "watch.py"), "--lanes"], 240)
    print("".join(ln + "\n" for ln in shown.splitlines()[MAXL:] if NEEDS_ACT.search(ln)), end="")     # never lost in the cut
    unseen([ln for ln in shown.splitlines() if NEEDS_ACT.search(ln)])        # shown here: the hourly script check does not wake on them again
    run("call slots (slots.py status)", [py, str(HERE / "slots.py"), "status"], 60)
    run("kit issues (issue.py list)", [py, str(HERE / "issue.py"), "list"], 90)
    run("Claude spend, last 24 h (cost.py)", [py, str(HERE / "cost.py"), "--hours", "24"], 180)
    cl = cleanup_script()
    if cl and "unused.py" not in Path(cl).read_text(errors="replace"):
        print(f"=== temp files ===\nNOT RUN: {cl} deletes without the in-use check -> route every delete through "
              "scripts/unused.py (gone / rgone in templates/site_cleanup.example.sh), then it runs here")
    elif cl:
        run(f"temp files deleted ({cl})", ["bash", cl], 600)
    else:
        print("=== temp files ===\nNO CLEANUP SCRIPT: write process/site_cleanup.sh from "
              "<template clone>/templates/site_cleanup.example.sh (PROCESS.md 'Regular check', Storage)")
    print("=== run-host scratch (sites.md Run scratch; the last sweep, a new one started) ===\n" + (scratch_start().strip() or "none yet"))
    run("storage (df)", ["df", "-h", "--output=pcent,avail,target", "."], 30)
    for tidy in sorted(Path("process/tidy").glob("*/check.txt")) or [Path("process/tidy/check.txt")]:
        if tidy.exists():
            print(f"=== last tidy of {tidy.parent.name if tidy.parent.name != 'tidy' else 'directives'} ({(time.time() - tidy.stat().st_mtime) / 3600:.1f} h ago) ===")
            print(tidy.read_text(errors="replace").strip() or "(empty: still running?)")
    print("=== Resume hook (kit-hook.sh log: time, trigger, root, folder, bytes, seconds) ===")
    print(resume_runs())
    ug = unscoped_general()
    if ug:
        print(f"=== UNSCOPED GENERAL ({len(ug)}): add `drv-n` or `scope: ...`, or write 'measured on ... only' "
              "(PROCESS.md 'General statements') ===")
        print("\n".join(ug[:MAXL]))
    sys.path.insert(0, str(HERE))
    import lab
    if lab.mode() != "lab":
        print("=== Codex in the choices, last 24 h (PROCESS.md 'Result reading', 'Joint plan') ===")
        print(consult())
    if lab.mode() == "lab":
        run("investigations (lab.py status)", [py, str(HERE / "lab.py"), "status"], 60)
    else:
        run("research review (review.py tick, owed; PROCESS.md 'Research review')", ["bash", "-c",
            f"'{py}' '{HERE / 'review.py'}' tick; '{py}' '{HERE / 'review.py'}' owed"], 150)
        run("plans (plan.py show)", [py, str(HERE / "plan.py"), "show"], 60)
        if Path("process/ideas").is_dir():
            run("idea cycles (idea.py show)", [py, str(HERE / "idea.py"), "show"], 60)
    if lab.mode() != "lab":
        print("=== RESEARCH.md Now and Queue ===")
        print(section("RESEARCH.md", ("Now", "Queue")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
