#!/usr/bin/env python3
"""What an experiment's runs have used and whether the next ones fit. Arithmetic on jobs.jsonl only; it judges nothing.

  budget.py <E> [--plan H --cap H] [--count PREFIX,PREFIX]   GPU-hours spent, open and planned; exit 1 when they pass the cap
  budget.py check <brief exec_pN.PROMPT.md>                  the brief's `Resources:` line (kit.sh `ex`); exit 1 says why

Resources: gpus <host>:<ids> | slurm <n> | none; writes <GB> GB to <path>, free <GB> GB (<command that showed it>);
           gpu_h <all runs of this call> of <cap> [counting <run_id prefix>, ...] [; shares <run_id>: <why>]
GPU-hours are allocated ones: every attempt counts, the failed and superseded too, and an open run counts up to now.
A run whose start, end or GPU count is not recorded cannot be counted: it is listed (`watch.py --reconcile` fills many)."""
import json
import os
import re
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

ROOM = 0.9       # part of the free space one call may plan to fill


def epoch(v):
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return datetime.fromisoformat(str(v)).timestamp()
    except ValueError:
        return None


def runs(path: Path) -> dict:
    """run_id -> its lines folded, the latest value of each field."""
    out = {}
    if path.is_file():
        for ln in path.read_text(errors="replace").splitlines():
            try:
                x = json.loads(ln)
            except ValueError:
                continue
            if isinstance(x, dict) and x.get("run_id"):
                if x.get("event") in ("start", "started") and x.get("t"):
                    x.setdefault("started_at", x["t"])
                out.setdefault(str(x["run_id"]), {}).update({k: v for k, v in x.items() if v is not None})
    return out


def is_open(r: dict) -> bool:
    return str(r.get("status", "")).lower() == "running" and not r.get("end")


def ids(v) -> set:
    return set(re.findall(r"\d+", v if isinstance(v, str) else json.dumps(v)))


def gpus(r: dict) -> set:
    return ids(r["gpu_ids"]) if r.get("gpu_ids") not in (None, "") else ids(r.get("gpu", ""))


def hours(r: dict):
    """Allocated GPU-hours of one run, None when the records do not say."""
    if isinstance(r.get("gpu_h"), (int, float)):
        return float(r["gpu_h"])
    g = r.get("gpus")
    g = g if isinstance(g, (int, float)) else len(gpus(r)) or None
    s = epoch(r.get("start")) or epoch(r.get("started_at")) or (epoch(r.get("launched")) if is_open(r) else None)
    e = time.time() if is_open(r) else epoch(r.get("end"))
    return None if g is None or not s or not e else float(g) * max(0.0, e - s) / 3600


def spent(exp: Path, count=()):
    total, opened, unknown = 0.0, 0.0, []
    for rid, r in runs(exp / "jobs.jsonl").items():
        if count and not rid.startswith(tuple(count)):
            continue
        h = hours(r)
        if h is None:
            unknown.append(rid)
        elif is_open(r):
            opened += h
        else:
            total += h
    return total, opened, unknown


def ledger(exp: Path, plan=0.0, cap=None, count=()):
    done, opened, unknown = spent(exp, count)
    total = done + opened + plan
    text = (f"{exp.name}{' ' + ', '.join(count) if count else ''}: GPU-h ended {done:.2f} + open so far {opened:.2f} + planned {plan:.2f} = "
            f"{total:.2f}" + (f" of {cap:g}" if cap is not None else ""))
    if unknown:
        text += f"; not counted, no start / end / GPU count recorded: {len(unknown)} ({', '.join(unknown[-4:])})"
    return text, cap is not None and total > cap


def lanes(text: str) -> set:
    """{(host, id)} of `gpus gs15:0,1 gs11:3`."""
    out = set()
    for host, g in re.findall(r"([A-Za-z][\w.-]*):\s*(\d+(?:\s*[,-]\s*\d+)*)", text):
        for part in g.split(","):
            a, _, b = part.strip().partition("-")
            out |= {(host.lower(), str(i)) for i in range(int(a), int(b or a) + 1)}
    return out


def resources(text: str):
    m = re.search(r"^\W*Resources:\s*(.*)$", text, re.M)
    return m.group(1).strip() if m else None


def held(root: Path, brief: Path, hosts: set) -> dict:
    """(host, id) -> who holds it: an open run of the project, or the brief of an executor call still running."""
    out = {}
    for f in sorted(root.glob("experiments/*/jobs.jsonl")):
        for rid, r in runs(f).items():
            if is_open(r):
                where = f"{r.get('where', '')} {r.get('host', '')}".lower()
                if re.search(r"\b(slurm|sbatch)\b", where):
                    continue                     # the scheduler assigns these
                for h in hosts:
                    if re.search(rf"(?<![\w-]){re.escape(h)}(?![\w-])", where):
                        out.update({(h, g): rid for g in gpus(r)})
    reg = root / "process/calls_running.txt"
    for ln in reg.read_text(errors="replace").splitlines() if reg.is_file() else []:
        p = ln.split()
        m = re.match(r"([\w.-]+)/exec_(\w+)$", p[1]) if len(p) > 1 else None
        if not m:
            continue
        pid, _, host = p[0].partition("@")
        if pid.isdigit() and host in ("", socket.gethostname(), socket.gethostname().split(".")[0]) and not os.path.exists(f"/proc/{pid}"):
            continue
        b = root / "experiments" / m.group(1) / "calls" / f"exec_{m.group(2)}.PROMPT.md"
        if b.resolve() == brief.resolve() or not b.is_file():
            continue
        freed = set()                            # lanes that call has already given back
        j = root / "experiments" / m.group(1) / "jobs.jsonl"
        for l2 in j.read_text(errors="replace").splitlines() if j.is_file() else []:
            if '"release"' in l2 and m.group(2) in l2:
                try:
                    freed |= lanes(str(json.loads(l2).get("lanes", "")))
                except ValueError:
                    pass
        out.update({k: p[1] for k in lanes((resources(b.read_text(errors="replace")) or "").split(";")[0]) - freed})
    return out


def check(brief: Path) -> str:
    exp = brief.resolve().parent.parent
    root = exp.parent.parent
    res = resources(brief.read_text(errors="replace"))
    form = ("'Resources: gpus <host>:<ids> | slurm <n> | none; writes <GB> GB to <path>, free <GB> GB (<command>); gpu_h <planned> of "
            "<cap> [counting <run_id prefix>, ...]'")
    if not res:
        return f"add {form}: the totals of the whole call, not of its first unit"
    res = re.sub(r"^gpus?\s+none\b", "none", res)     # 'gpus none' (as the form reads) means no GPU (261220-1136)
    gp = re.match(r"gpus?\s+\S+|slurm\s+\d+|none\b", res)
    wr = re.search(r"writes\s+([\d.]+)\s*GB(?:\s+to\s+(\S+?),?\s+free\s+([\d.]+)\s*GB\s*\(.{2,}?\))?", res)
    gh = re.search(r"gpu_h\s+([\d.]+)\s+of\s+([\d.]+)(?:\s+counting\s+([^;]+))?", res)
    if not gp or not wr or not gh or (float(wr.group(1)) > 1 and not wr.group(3)):
        return f"Resources is incomplete (free space is needed from 1 GB on): {form}"
    if wr.group(3) and float(wr.group(1)) > ROOM * float(wr.group(3)):
        return (f"it writes {wr.group(1)} GB with {wr.group(3)} GB free on {wr.group(2)} (at most 90 % of the free space): process it in "
                "parts, write elsewhere, or keep less")
    mine = lanes(res.split(";")[0])
    if gp.group(0).startswith("gpu") and not mine:
        return f"name each GPU as <host>:<ids>: {form}"
    ok = set(re.findall(r"shares\s+([\w./-]+)\s*:\s*\S", res))
    taken = {k: v for k, v in held(root, brief, {h for h, _ in mine}).items() if k in mine and v not in ok}
    if taken:
        who = ", ".join(f"{h}:{g} ({v})" for (h, g), v in sorted(taken.items()))
        return (f"GPU already assigned: {who}. Give this call other GPUs, start it when they are released, or (an ended run: "
                "`watch.py --reconcile`) add '; shares <run_id>: <why both fit>'")
    count = [c.strip() for c in (gh.group(3) or "").split(",") if c.strip()]
    text, over = ledger(exp, float(gh.group(1)), float(gh.group(2)), count)
    if over:
        return f"over the cap: {text}. Make the test smaller; a higher cap is the plan's or the user's"
    print(f"ex: {text}", file=sys.stderr)
    return ""


def main(a: list) -> int:
    if len(a) == 2 and a[0] == "check":
        why = check(Path(a[1]))
        if why:
            print(why, file=sys.stderr)
        return 1 if why else 0
    if not a or a[0].startswith("-"):
        print(__doc__)
        return 2
    opt = dict(zip(a[1::2], a[2::2]))
    exp = Path(a[0]) if Path(a[0]).is_dir() else Path("experiments") / a[0]
    if not exp.is_dir():
        print(f"budget: no {exp}", file=sys.stderr)
        return 2
    text, over = ledger(exp, float(opt.get("--plan", 0)), float(opt["--cap"]) if "--cap" in opt else None,
                        [c for c in opt.get("--count", "").split(",") if c])
    print(text + (" -> OVER THE CAP: do not start" if over else ""))
    return 1 if over else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
