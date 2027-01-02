#!/usr/bin/env python3
"""The project's own research review (user 12-20; prompts/lab_review6.md): blind reviewers, Codex astra medium and Claude Fable medium
(Gemini Neon a third while its weekly quota is above FLOOR %: lab.py gemini_off), read the project from its raw records twice a day, at noon and midnight (fixed
windows from LAB_FIRST) and each recommends one direction (D ids), with blockers (B ids) only for an invalid running step. The merge
puts each reviewer's whole analysis under its direction, authors hidden; the researcher answers with `lab.py choose`. No decision is made here.

  python3 scripts/review.py tick       (hourly.py runs it) merge a finished review; start one when due; prints what needs an act
  python3 scripts/review.py due        why a review is due now, or nothing
  python3 scripts/review.py owed       reviews no `lab.py choose` row answers yet (the hourly script check says them)
  python3 scripts/review.py merge <id> findings.md from the reviewers' answers

None while process/review/pause exists."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from block import block  # noqa: E402

R = Path("process/review")
STATE = R / "state.json"
CAP = int(os.environ.get("REVIEW_CAP", "2"))           # reviews a day at most (tests: 0)
GAP_H = float(os.environ.get("REVIEW_GAP_H", "12"))    # twice a day, no event triggers (user 01-02: of 41 at every 6 h both judges called 8 a loss to skip, and the others mostly a delay or nothing: partner and decide hold the same, work/0102-revcheck)
WHO = ("codex", "claude", "gemini")
KST = timezone(timedelta(hours=9))
FLOOR = int(os.environ.get("REVIEW_GEMINI_FLOOR", "20"))  # weekly % left under which Gemini leaves the reviews


def now() -> float:
    return float(os.environ.get("REVIEW_NOW") or time.time())


def load() -> dict:
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def save(s: dict) -> None:
    R.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, indent=1) + "\n")


def today(s: dict) -> int:
    return s.get("days", {}).get(datetime.fromtimestamp(now(), KST).strftime("%Y-%m-%d"), 0)


def last_start(s: dict) -> float:
    if s.get("started"):
        return float(s["started"])
    ds = [d.stat().st_mtime for d in R.glob("*/") if d.is_dir()] if R.is_dir() else []
    return max(ds, default=0.0)


def began(f: Path) -> float:
    """When the review of a file in its folder began. Its id (MMDD-HHMM) has no year: the newest such time that is not ahead of now (by the name
    alone every January review was given 12-31's as the last one; file times do not survive a clone)."""
    for y in (0, 1):
        try:
            t = datetime.strptime(f"{datetime.fromtimestamp(now(), KST).year - y}-{f.parent.name}", "%Y-%m%d-%H%M").replace(tzinfo=KST).timestamp()
        except ValueError:
            continue
        if t <= now() + 3600:
            return t
    return 0.0


LAB_FIRST = 1797778800.0    # 2026-12-21 00:00 KST, the day of the first project review in lab mode: windows at 00:00 and 12:00


def due(s: dict) -> str:
    if (R / "pause").exists() or today(s) >= CAP or now() < LAB_FIRST:
        return ""
    slot = LAB_FIRST + int((now() - LAB_FIRST) // (GAP_H * 3600)) * GAP_H * 3600    # fixed windows: hourly polling does not drift
    return "" if last_start(s) >= slot else f"lab review window {datetime.fromtimestamp(slot, KST).strftime('%m-%d %H:%M')}"


def start(why: str, s: dict) -> str:
    n = int(s.get("count", 0))
    rid = datetime.fromtimestamp(now(), KST).strftime("%m%d-%H%M")
    d = R / rid
    if d.exists():
        return ""
    import lab
    gem = lab.gemini_off("review", FLOOR)      # under the floor what is left is kept for the idea authors
    seats = [m for m in WHO if m != "gemini" or not gem]
    pr = "lab_review6.md"
    last = sorted(R.glob("*/findings.md"), key=began)
    try:
        import gpus
        used = "\n".join(gpus.use(24)) + "\n"
    except Exception as x:                               # noqa: BLE001  (a table never keeps a review from starting)
        used = f"no table this time ({type(x).__name__}: {x})\n"
    tracks = "".join(f"Track {n} is worked on by a session of its own beside the lead's: {', '.join(t['exps']) or 'no investigation yet'}\n" for n, t in (lab.hook().tracks(".") if Path("process/tracks.json").is_file() else {}).items())
    for k, m in enumerate(seats):
        P = d / m
        P.mkdir(parents=True)
        (P / "PROMPT.md").write_text((HERE.parent / "prompts" / "review_principle.md").read_text() +
                                     next(f for f in (Path("prompts") / pr, HERE.parent / "prompts" / pr) if f.is_file()).read_text())
        (P / "root.txt").write_text(str(Path.cwd().resolve()) + "\n")
        (P / "event.md").write_text(f"Why now: {why}.\nReviewers: {', '.join(seats)}" + (f" ({gem}: Gemini sits out)" if gem else "") + ".\n" + tracks)
        (P / "gpu_use.txt").write_text(used)
        if last:
            ch = rows_answering().get(last[-1].parent.name)
            (P / "last.md").write_text(last[-1].read_text() + (f"\n## The researcher's choice\n{json.dumps(ch)}\n" if ch else ""))
    s["count"] = n + 1
    s["started"] = now()
    day = datetime.fromtimestamp(now(), KST).strftime("%Y-%m-%d")
    s["days"] = {day: today(s) + 1}
    s["running"] = rid
    save(s)
    if os.environ.get("REVIEW_NO_RUN"):                 # tests: the packets only
        return rid
    launch(rid)
    return rid


def launch(rid: str) -> None:
    """review_run: every seat folder without an answer, then the merge."""
    d = R / rid
    p = subprocess.Popen(["bash", "-c", f"source '{HERE}/kit.sh'; review_run {rid}"], stdin=subprocess.DEVNULL,
                         stdout=open(d / "run.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
    (d / "pid").write_text(f"{p.pid}\n")


def retry(s: dict) -> str:
    """The newest review with a failed seat, not answered yet, runs that seat once more and is merged again (12-21 03:45: every
    Codex seat failed on a cron PATH bug and the review went out with Fable's findings alone)."""
    done = rows_answering()
    for d in sorted(R.glob("*/failed.txt"), key=lambda f: f.stat().st_mtime)[-1:]:
        rid = d.parent.name
        if rid in done or rid in (s.get("retried") or []) or now() - d.stat().st_mtime > GAP_H * 3600:
            continue
        import lab
        again = [m for m in d.read_text().split() if m != "gemini" or not lab.gemini_off("review", FLOOR)]
        if not again:
            continue
        for m in again:
            for f in ("answer.md", "answer.json"):
                (R / rid / m / f).unlink(missing_ok=True)
        for f in ("failed.txt", "findings.md", "authors.json"):
            (R / rid / f).unlink(missing_ok=True)
        s["retried"] = (s.get("retried") or [])[-9:] + [rid]
        s["running"] = rid
        save(s)
        if not os.environ.get("REVIEW_NO_RUN"):
            launch(rid)
        return rid
    return ""


def answers(d: Path) -> dict:
    out = {}
    for m in WHO:
        f = d / m / "answer.md"
        if f.is_file():
            b = block(f.read_text(errors="replace"), "review")
            out[m] = b if isinstance(b, dict) else {"findings": [], "unreadable": True}
    return out


def analysis(seat: Path, tag: str) -> list:
    """The reviewer's whole answer under its direction (user 12-21: the merge kept only the block, so the progress account, the root
    cause and the comparisons never reached the researcher). The block is the summary above; the author's name is left out."""
    f = seat / "answer.md"
    if not f.is_file():
        return []
    t = re.sub(r"```review\b.*?```", "", f.read_text(), flags=re.S).strip()
    t = re.sub(r"\s*\((?:Claude|Codex|Fable|Opus|Gemini|astra)[^)]*\)", "", t, flags=re.I)
    body, fence = [], False
    for ln in t.splitlines():                           # demote Markdown headings, never a line inside a code fence
        fence ^= ln.lstrip().startswith("```")
        body.append("####" + ln.lstrip("#") if ln.startswith("#") and not fence else ln)
    return [f"### {tag}: the reviewer's whole analysis (read it all before choosing)", ""] + body + [""]


def merge(rid: str) -> int:
    d = R / rid
    got = answers(d)
    who, dirs, blocks = {}, [], []
    for m, b in got.items():
        if isinstance(b.get("direction"), dict) and b["direction"].get("next"):    # user 12-21: a review gives direction
            dirs.append((m, b["direction"]))
        blocks += [(m, x) for x in (b.get("blockers") or []) if isinstance(x, dict) and x.get("claim")]
    import random
    random.Random(rid).shuffle(dirs)
    seats = sorted({m for m in WHO if (d / m).is_dir()})
    bad = [m for m in seats if m not in got or got[m].get("unreadable")]
    if bad:
        (d / "failed.txt").write_text(" ".join(bad) + "\n")
    ask = (f'Choose on the wake that shows it: `python3 scripts/lab.py choose {rid} <{" | ".join(f"D{k}" for k in range(1, len(dirs) + 1))}{" | both" if len(dirs) == 2 else " | several: " + chr(34) + "D1 D3" + chr(34) if len(dirs) > 2 else ""} | "own: ..."> --why "..." '
           f'--test "<the next decisive test>" [--for <the investigation that owes it>]' + "".join(f' --blocker B{k}="<done: how it was resolved | what will be done: it is owed until then>"' for k in range(1, len(blocks) + 1)) +
           '` (one answer per review, the root decisions.jsonl; it puts the test and each open blocker into `lab.py owe` itself: add there only what else you take). Read each whole analysis first; then tell the user '
           "each reviewer's account of the progress and its root cause, each direction, and what you do.")
    out = [f"# Research review {rid} ({len(got) - sum(1 for m in got if got[m].get('unreadable'))} of {len(seats)} reviewers answered; authors hidden until the decisions row)", "",
           next((x.read_text().strip() for x in (d / m / "event.md" for m in seats) if x.is_file()), ""), "", ask, ""]
    for k, (m, x) in enumerate(blocks, 1):
        who[f"B{k}"] = m
        out += [f"## B{k} (blocker: the running step may be invalid)", f"- claim: {x.get('claim')}", f"- evidence: {x.get('evidence', '')}",
                f"- fix: {x.get('fix', '')}", ""]
    for k, (m, x) in enumerate(dirs, 1):
        who[f"D{k}"] = m
        out += [f"## D{k} (direction)", f"- next: {x.get('next')}", f"- why: {x.get('why', '')}", f"- evidence: {x.get('evidence', '')}",
                f"- test: {x.get('test', '')}; cost: {x.get('cost', '')}", f"- decide: {x.get('decide', '')}", ""] + analysis(d / m, f"D{k}")
    for m in seats:                                     # a seat with no direction (blockers only, or an unparsed block) keeps its analysis
        if (d / m / "answer.md").is_file() and m not in {s for s, _ in dirs}:
            out += analysis(d / m, "Another reviewer (no direction" + (": blockers " + ", ".join(b for b, s in who.items() if s == m and b[0] == "B")
                                                                      if any(s == m and b[0] == "B" for b, s in who.items()) else "") + ")")
    if not dirs and not blocks:
        out.append("No reviewer answered: the review failed (run.log)." if len(bad) == len(seats) else "No direction given (the analyses above).")
    (d / "findings.md").write_text("\n".join(out) + "\n")
    (d / "authors.json").write_text(json.dumps(who) + "\n")
    if dirs or blocks:                                  # said at once (hooks/status-hook.py gives it on)
        import lab
        lab.news(owed_line(rid))
    return 0


def rows_answering() -> dict:
    out = {}
    for f in (Path("decisions.jsonl"), Path("knowledge/decisions.jsonl")):
        for ln in f.read_text(errors="replace").splitlines() if f.is_file() else []:
            try:
                x = json.loads(ln)
            except ValueError:
                continue
            m = re.search(r"process/review/([\w-]+)", str(x.get("review", ""))) if isinstance(x, dict) else None
            if m:
                out[m.group(1)] = x
    return out


def owed_line(rid: str) -> str:
    """The one text of a review's act line (the merge says it at once, the hourly check while it is owed: told once)."""
    b = re.search(r"^## B\d+\b", (R / rid / "findings.md").read_text(errors="replace"), re.M)
    return (f"REVIEW {rid}: {'a reviewer finds the running step may be invalid: check that first, at once; then ' if b else ''}choose a direction with "
            f"`python3 scripts/lab.py choose {rid} ...` (process/review/{rid}/findings.md)")


def owed() -> list:
    """Reviews with directions (D ids) no row chooses among, or a blocker (B id) the row does not resolve. Reviews of the old PI process
    (F ids only) are not owed any more (12-21: the PI process was deleted)."""
    ans, out = rows_answering(), []
    for f in sorted(R.glob("*/findings.md"), key=began):
        text = f.read_text(errors="replace")
        bs, ds = set(re.findall(r"^## (B\d+)\b", text, re.M)), re.search(r"^## D\d+\b", text, re.M)
        x = ans.get(f.parent.name) or {}
        x = x if isinstance(x, dict) else {}
        if bs - set((x.get("blockers") or {}).keys()) or (ds and not x.get("chosen")):
            out.append(f.parent.name)
    return out


def alive(pid: str) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def tick() -> int:
    if not Path("CHARTER.md").is_file():
        return 0
    s = load()
    rid = s.get("running")
    if rid:
        d = R / rid
        pid = (d / "pid").read_text().strip() if (d / "pid").is_file() else ""
        if pid and alive(pid):
            return 0
        if not (d / "findings.md").is_file():
            merge(rid)
        s["running"] = ""
        save(s)
        if (d / "failed.txt").is_file():
            print(f"REVIEW FAILED {rid}: no usable answer from {(d / 'failed.txt').read_text().strip()} (process/review/{rid}/run.log)"
                  + ("" if rid in (s.get("retried") or []) else "; that seat runs once more, answer the merged findings then"))
    if not s.get("running") and retry(s):
        return 0
    why = due(s)
    if why and not s.get("running"):
        start(why, s)
    return 0


def main(a: list) -> int:
    c = a[0] if a else ""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if c == "tick":
        return tick()
    if c == "due":
        print(due(load()))
        return 0
    if c == "owed":
        for r in owed():
            print(owed_line(r))
        return 0
    if c == "merge" and len(a) == 2:
        return merge(a[1])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
