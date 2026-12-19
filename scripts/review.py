#!/usr/bin/env python3
"""The project's own research review (PROCESS.md "Research review"; user 12-20): three blind reviewers (Codex astra medium, Claude Opus
medium, Gemini Neon medium) answer prompts/review.md from the raw records when something happened, and the PI answers every finding in
one decisions.jsonl row at the next regular check. No decision is made here: the script starts the review when it is due and lists
the findings unchanged, authors hidden.

  python3 scripts/review.py tick       (hourly.py runs it) merge a finished review; start one when due; prints what needs an act
  python3 scripts/review.py due        why a review is due now, or nothing
  python3 scripts/review.py owed       reviews whose findings no decisions.jsonl row answers yet (the regular check prints them)
  python3 scripts/review.py merge <id> findings.md from the reviewers' answers

Due (at most CAP a KST day; none while process/review/pause exists): the first tick after the kit brings this (at once, user 12-20);
a newly agreed plan or a new idea-cycle trial (before its run); six hours without a decision-changing result (a reading, an agreed
plan, a selection or winner), then every twelve hours while that stays so. Gemini joins only while its weekly quota allows the day's
share (about 1 % a call); otherwise the review runs with two and says so."""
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
from candidates import block  # noqa: E402

R = Path("process/review")
STATE = R / "state.json"
CAP = int(os.environ.get("REVIEW_CAP", "4"))
QUIET_H, AGAIN_H = 6.0, 12.0
WHO = ("codex", "claude", "gemini")
EXTRA = (["2"], ["3"], ["4", "5"])                     # items 1 and 6 for everyone; the rest rotate (one each)
KST = timezone(timedelta(hours=9))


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


def plans() -> dict:
    return {f.parent.name: f.stat().st_mtime for f in Path("process/plans").glob("*/plan.md")}


def trials() -> dict:
    return {f.parent.name: f.stat().st_mtime for f in Path("process/ideas").glob("*/trial.md")}


def last_result() -> float:
    """When the course last changed: a reading, an agreed plan, a selection or a winner."""
    fs = [*Path("process/readings").glob("*/reading.md"), *Path("process/plans").glob("*/plan.md"),
          *Path("process/ideas").glob("*/select.md"), *Path("process/ideas").glob("*/winner.md")]
    return max((f.stat().st_mtime for f in fs), default=0.0)


def today(s: dict) -> int:
    return s.get("days", {}).get(datetime.fromtimestamp(now(), KST).strftime("%Y-%m-%d"), 0)


def due(s: dict) -> str:
    if (R / "pause").exists() or today(s) >= CAP:
        return ""
    if not s.get("count"):
        return "first review: the kit just brought the project's own review (user 12-20)"
    p = [k for k in plans() if k not in s.get("plans", [])]
    t = [k for k, m in trials().items() if s.get("trials", {}).get(k) != m]
    if p or t:
        return "before a run: " + ", ".join([*(f"plan {k} agreed" for k in p), *(f"trial of {k} written" for k in t)])
    last = last_result()
    if now() - last >= QUIET_H * 3600:
        b = s.get("blockage") or {}
        if b.get("since") != last:
            return f"{QUIET_H:.0f} h without a decision-changing result (last {datetime.fromtimestamp(last, KST):%m-%d %H:%M})"
        if now() - b.get("reviewed", 0) >= AGAIN_H * 3600:
            return f"still no decision-changing result since {datetime.fromtimestamp(last, KST):%m-%d %H:%M}: again after {AGAIN_H:.0f} h"
    return ""


def gemini_ok() -> str:
    """Empty when Gemini may take a seat today, else why not: the weekly quota left over the days to its reset, about 1 % a call."""
    g = os.environ.get("GEMINI") or str(Path.home() / ".gemini/bin/agy")
    try:
        out = subprocess.run([g, "usage"], capture_output=True, text=True, timeout=25, stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.TimeoutExpired):
        return "agy not reachable"
    m = re.search(r"^Gemini Models\tWeekly Limit Remaining\t(\d+)%\t(\S+)", out, re.M)
    if not m:
        return ""                                       # unknown: the call itself is skipped when capped
    left, reset = int(m.group(1)), datetime.fromisoformat(m.group(2).replace("Z", "+00:00")).timestamp()
    share = left / max(1.0, (reset - now()) / 86400)
    used = 0
    f = Path.home() / f".cache/rloop/gemini_usage_{datetime.fromtimestamp(now()).strftime('%Y%m%d')}.json"
    try:
        used = sum(int(v) for v in json.loads(f.read_text()).values() if isinstance(v, int))
    except (OSError, ValueError):
        pass
    return "" if used + 1 <= share else f"Gemini's share today is used ({used} calls, {share:.0f} % a day left of {left} %)"


def start(why: str, s: dict) -> str:
    n = int(s.get("count", 0))
    rid = datetime.fromtimestamp(now(), KST).strftime("%m%d-%H%M")
    d = R / rid
    if d.exists():
        return ""
    gem = gemini_ok()
    seats = [m for m in WHO if m != "gemini" or not gem]
    last = sorted(R.glob("*/findings.md"))
    for k, m in enumerate(seats):
        P = d / m
        P.mkdir(parents=True)
        (P / "PROMPT.md").write_text(next(f for f in (Path("prompts/review.md"), HERE.parent / "prompts/review.md") if f.is_file()).read_text())
        (P / "root.txt").write_text(str(Path.cwd().resolve()) + "\n")
        (P / "event.md").write_text(f"Why now: {why}.\nReviewers: {', '.join(seats)}" + (f" ({gem}: Gemini sits out)" if gem else "") + ".\n")
        (P / "assigned.md").write_text("Your items: 1, 6 and " + " and ".join(EXTRA[(n + WHO.index(m)) % 3]) + ".\n")
        if last:
            (P / "last.md").write_text(last[-1].read_text())
    s["count"] = n + 1
    day = datetime.fromtimestamp(now(), KST).strftime("%Y-%m-%d")
    s["days"] = {day: today(s) + 1}
    s["plans"], s["trials"] = sorted(plans()), trials()
    lr = last_result()
    if now() - lr >= QUIET_H * 3600:
        s["blockage"] = {"since": lr, "reviewed": now()}
    s["running"] = rid
    save(s)
    if os.environ.get("REVIEW_NO_RUN"):                 # tests: the packets only
        return rid
    kd = HERE
    p = subprocess.Popen(["bash", "-c", f"source '{kd}/kit.sh'; review_run {rid}"], stdin=subprocess.DEVNULL,
                         stdout=open(d / "run.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
    (d / "pid").write_text(f"{p.pid}\n")
    return rid


def answers(d: Path) -> dict:
    out = {}
    for m in WHO:
        f = d / m / "answer.md"
        if f.is_file():
            b = block(f.read_text(errors="replace"), "review")
            out[m] = b if isinstance(b, dict) else {"findings": [], "unreadable": True}
    return out


def merge(rid: str) -> int:
    d = R / rid
    got = answers(d)
    rows, ideas, who = [], [], {}
    for m, b in got.items():
        for x in (b.get("findings") or [])[:3]:
            if isinstance(x, dict) and x.get("claim"):
                rows.append((m, x))
        if isinstance(b.get("idea"), dict) and b["idea"].get("text"):
            ideas.append((m, b["idea"]))
    import random
    random.Random(rid).shuffle(rows)
    seats = sorted({m for m in WHO if (d / m).is_dir()})
    out = [f"# Research review {rid} ({len(got)} of {len(seats)} reviewers answered; authors hidden until the decisions row)", "",
           (d / seats[0] / "event.md").read_text().strip() if seats else "", "",
           "Answer every finding in ONE decisions.jsonl row at the next regular check: "
           f'{{"review": "process/review/{rid}", "taken": ["F1"], "not": {{"F2": "why, with the file"}}}}. A finding not taken goes to the next plan '
           "(process/review/open.md, read by both plan authors and the referee).", ""]
    for k, (m, x) in enumerate(rows, 1):
        who[f"F{k}"] = m
        out += [f"## F{k}{'  NOW: the running step may be invalid' if x.get('now') is True else ''}",
                f"- claim: {x.get('claim')}", f"- evidence: {x.get('evidence', '')}", f"- consequence: {x.get('consequence', '')}",
                f"- fix: {x.get('fix', '')}", ""]
    for k, (m, i) in enumerate(ideas, 1):
        who[f"I{k}"] = m
        out += [f"## I{k} (idea)", f"- {i.get('text')}", f"- test: {i.get('test', '')}; cost: {i.get('cost', '')}", ""]
    if not rows and not ideas:
        out.append("No finding: nothing would change what is done.")
    (d / "findings.md").write_text("\n".join(out) + "\n")
    (d / "authors.json").write_text(json.dumps(who) + "\n")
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


def owed() -> list:
    ans = rows_answering()
    return [f.parent.name for f in sorted(R.glob("*/findings.md")) if f.parent.name not in ans and "No finding" not in f.read_text()]


def open_findings() -> None:
    """process/review/open.md: findings the PI did not take, with its reason, for the next plan's authors and referee."""
    out = ["# Review findings the PI did not take (for both plan authors and the referee; process/review/*/findings.md)", ""]
    for rid, x in sorted(rows_answering().items()):
        f = R / rid / "findings.md"
        if not f.is_file() or not isinstance(x.get("not"), dict):
            continue
        text = f.read_text(errors="replace")
        for fid, why in x["not"].items():
            m = re.search(rf"^## {re.escape(fid)}\b.*?\n(.*?)(?=^## |\Z)", text, re.M | re.S)
            if m:
                out += [f"## {rid} {fid} (PI: {' '.join(str(why).split())})", m.group(1).strip(), ""]
    if len(out) > 2:
        (R / "open.md").write_text("\n".join(out) + "\n")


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
        text = (d / "findings.md").read_text()
        if "NOW: the running step" in text:
            print(f"REVIEW NOW {rid}: a reviewer finds the running step may be invalid: check it in the files at once (process/review/{rid}/findings.md)")
    open_findings()
    why = due(s)
    if why and not s.get("running"):
        start(why, s)
    return 0


def main(a: list) -> int:
    c = a[0] if a else ""
    if c == "tick":
        return tick()
    if c == "due":
        print(due(load()))
        return 0
    if c == "owed":
        for r in owed():
            print(f"REVIEW {r}: answer every finding in one decisions.jsonl row (process/review/{r}/findings.md)")
        return 0
    if c == "merge" and len(a) == 2:
        return merge(a[1])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
