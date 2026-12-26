#!/usr/bin/env python3
"""Which GPUs of our own servers are free: the one place that looks (user 12-26: gs14 was lost to another user and gs11 stood empty while each project
asked its own script, its notes or its memory). No decisions.

  python3 scripts/gpus.py             every server of the `First GPUs:` lines of this machine's block in process/sites.md, now
  python3 scripts/gpus.py pick <host> <pid>   (the wrapper of a run given `--on <host>`, never by hand) waits its turn for any card there, prints its number

Free = under 1 GB used, under 5% at work and not held by a `--on` run of this user on this machine (a lock per host:gpu, shared by all projects). lab.py run looks at every launch,
watch.py --lanes at every hourly check. A line that ends `:: paused <why>` is a server the user took away: never connected to, never named. Nothing seen is kept as a fact."""
import concurrent.futures
import fcntl
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
LOCKS = Path(os.environ.get("KIT_GPU_LOCKS", Path.home() / ".cache" / "rloop" / "gpu_locks"))
POLL, SURE = float(os.environ.get("KIT_GPU_POLL", 60)), float(os.environ.get("KIT_GPU_SURE", 10))


def servers() -> tuple:
    """([{host, ids, ssh}] in order, [names of paused ones], [lines not readable])."""
    import sites
    use, away, bad = [], [], []
    for ln in sites.mine()[1] or []:
        if not (m := re.match(r"^\s*-\s*First GPUs\s*:\s*(.+)$", ln)):
            continue
        part = [x.strip().strip("`") for x in m.group(1).split("::")]
        if part[-1].lower().startswith("paused"):
            away.append(part[0])
            continue
        ids = {i for a, b in re.findall(r"(\d+)(?:-(\d+))?", part[1] if len(part) > 1 else "") for i in range(int(a), int(b or a) + 1)}
        if len(part) < 3 or not ids or not re.fullmatch(r"[\w.-]+", part[0]):
            bad.append(ln.strip())
        else:
            use.append({"host": part[0], "ids": sorted(ids), "ssh": part[2]})
    return use, away, bad


def held(host: str, i: int) -> bool:
    f = LOCKS / f"{host}_{i}.lock"
    if not f.exists():
        return False
    with f.open("a") as h:
        try:
            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except OSError:
            return True


def see(s: dict) -> dict:
    """One server now: {host, free, ours, other, err}; err: not reached this time, nothing is known."""
    try:
        c = subprocess.run(["bash", "-c", f"{s['ssh']} nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits"], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=float(os.environ.get("KIT_SSH_TIMEOUT", 30)))
        rows = re.findall(r"^\s*(\d+)\s*,\s*(\d+)\s*(?:,\s*(\d+))?", c.stdout, re.M) if c.returncode == 0 else []
        mem = {int(a): int(b) < 1000 and int(u or 0) < 5 for a, b, u in rows}
        err = "" if mem else (c.stderr or c.stdout).strip()[-300:] or f"rc {c.returncode}, no answer"
    except subprocess.TimeoutExpired:
        mem, err = {}, "no answer in time"
    out = {"host": s["host"], "free": [], "ours": [], "other": [], "err": f"{s['host']} not reached this time ({s['ssh']}: {err})" if err else ""}
    for i in s["ids"]:
        if i in mem:
            out["ours" if held(s["host"], i) else "free" if mem[i] else "other"].append(i)
    return out


def look() -> list:
    use = servers()[0]
    with concurrent.futures.ThreadPoolExecutor(max(1, len(use))) as ex:
        return list(ex.map(see, use))


def lanes() -> tuple:
    """(lines for watch.py --lanes, is a lane of a project's own probe one of these servers: this look speaks for it)."""
    out = []
    for s in look():
        out += [s["err"]] if s["err"] else [f"idle {s['host']}:{i} (free)" for i in s["free"]] + [f"busy {s['host']}:{i} (a run of ours)" for i in s["ours"]] \
            + [f"busy {s['host']}:{i} (in use)" for i in s["other"]]
    use, away, bad = servers()
    names = [s["host"] for s in use] + away
    return out + [f"`First GPUs:` line not readable: {b}" for b in bad], lambda lane: any(n == lane or n.endswith("-" + lane) for n in names)


def born(pid) -> str:
    try:
        t = open(f"/proc/{int(pid)}/stat").read().rsplit(")", 1)[1].split()
        return "" if t[0] == "Z" else t[19]
    except (OSError, ValueError, IndexError):
        return ""


def line(host: str) -> list:
    """The runs of this machine that wait for any card of a host, first come first; a dead one's ticket goes."""
    d, me = LOCKS / "line" / host, socket.gethostname().split(".")[0]
    out = []
    for f in sorted(d.glob(f"*_{me}_*")) if d.is_dir() else []:
        _, _, pid, b = f.name.rsplit("_", 3)
        if born(pid) == b:
            out.append(f)
        else:
            f.unlink(missing_ok=True)
    return out


def pick(host: str, pid: str) -> int:
    """Waits for this run's turn, then for a card seen free twice, SURE seconds apart. Only the first in line looks. The caller takes the card's lock
    and removes its ticket (`leave`); a card another run locked in between is looked for again."""
    d, tail = LOCKS / "line" / host, f"_{socket.gethostname().split('.')[0]}_{pid}_{born(pid)}"
    d.mkdir(parents=True, exist_ok=True)
    me = next((f for f in line(host) if f.name.endswith(tail)), None) or d / f"{time.time_ns()}{tail}"
    me.touch()
    now = lambda: next((x for x in servers()[0] if x["host"] == host), None)      # read again before every look: the user may have paused it
    while born(pid):
        if not (s := now()):
            print(f"{host} is not one of the servers to use any more (process/sites.md, First GPUs)", file=sys.stderr)
            return 1
        if line(host)[:1] != [me]:
            time.sleep(min(2, POLL))
            continue
        if free := see(s)["free"]:
            time.sleep(SURE)
            if (s := now()) and (sure := [i for i in see(s)["free"] if i in free]):
                print(sure[0])
                return 0
        time.sleep(POLL)
    return 1


def main(a: list) -> int:
    if a[:1] == ["pick"] and len(a) == 3:
        return pick(a[1], a[2])
    if a[:1] == ["leave"] and len(a) == 3:
        for f in (LOCKS / "line" / a[1]).glob(f"*_{socket.gethostname().split('.')[0]}_{a[2]}_*"):
            f.unlink(missing_ok=True)
        return 0
    if a:
        print(__doc__)
        return 1
    for s in look():
        q = len(line(s["host"]))
        print(s["err"] or f"{s['host']}: free {', '.join(map(str, s['free'])) or 'none'}; runs of ours on {', '.join(map(str, s['ours'])) or 'none'}; "
              f"in use {', '.join(map(str, s['other'])) or 'none'}" + (f"; {q} waiting in line" if q else ""))
    for b in servers()[2]:
        print(f"not readable: {b} (<host> :: <gpus, 0-3,5> :: <ssh command> [:: paused <why>])")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
