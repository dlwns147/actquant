#!/usr/bin/env python3
"""Which GPUs of our own servers are free: the one place that looks (user 12-26: gs14 was lost to another user and gs11 stood empty while each project
asked its own script, its notes or its memory). No decisions.

  python3 scripts/gpus.py             every server of the `First GPUs:` lines of this machine's block in process/sites.md, now
  python3 scripts/gpus.py use [hours]   how much the cards our runs held have worked, per investigation and place (runs/rK/gpu_use.json; the 6-hour reviews get it)
  python3 scripts/gpus.py pick <host> <pid>   (the wrapper of a run given `--on <host>`, never by hand) waits its turn for any card there, prints its number

Free = under 1 GB used, under 5% at work and not held by a `--on` run of this user on this machine (a lock per host:gpu, shared by all projects). lab.py run looks at every launch,
watch.py --lanes at every hourly check. A line that ends `:: paused <why>` is a server the user took away: never connected to, never named. Nothing seen is kept as a fact."""
import concurrent.futures
import fcntl
import json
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


LOOK = float(os.environ.get("KIT_GPU_LOOK", 300))
ASK = "nvidia-smi --query-gpu=index,utilization.gpu,power.draw,power.limit --format=csv,noheader,nounits"


def readings(text: str) -> dict:
    """{card: [(utilization, share of the power limit or None)]} from the lines of ASK; a card whose utilization is not told is left out."""
    out: dict = {}
    for i, u, a, b in re.findall(r"^\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([^,\n]*),\s*([^,\n]*))?\s*$", text, re.M):
        try:
            w = float(a) / float(b)
        except (ValueError, ZeroDivisionError):
            w = None
        out.setdefault(int(i), []).append((int(u), w))
    return out


def work(host: str, after: float) -> tuple:
    """(when, readings of every card) of the last look at one of our servers taken after `after`, else (0, {}): ten readings in one ssh every LOOK seconds a server, whichever
    run asks first, shared by all projects. For the record of a run's own cards only: which card is free is never read from it."""
    d = LOCKS / "work"
    d.mkdir(parents=True, exist_ok=True)
    f, s = d / f"{host}.json", next((x for x in servers()[0] if x["host"] == host), None)       # read again each time: the user may have paused it
    if not s:
        return 0, {}
    with (d / f"{host}.lock").open("a") as h:
        try:
            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return 0, {}                                      # another run is looking: read at the next round
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            r = {"t": 0, "out": ""}
        if time.time() - r["t"] >= LOOK:
            r = {"t": time.time(), "out": ""}
            try:
                r["out"] = subprocess.run(["bash", "-c", f"{s['ssh']} timeout 10 {ASK} -l 1"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=40).stdout
            except subprocess.TimeoutExpired:
                pass
            tmp = d / f"{host}.json.{os.getpid()}"
            tmp.write_text(json.dumps(r) + "\n")
            os.replace(tmp, f)
    return (r["t"], readings(r["out"])) if r["t"] > after else (0, {})


def tally(run: Path, t: float, seen: dict) -> None:
    """Adds one look to runs/rK/gpu_use.json. seen: {place: {card: readings}}, place = the server or the Slurm job. Per place and clock hour, each card one count a look:
    [looks, sum of utilization, looks that did nothing, looks that were slow, looks with power told, sum of its share]; slow = at work, but under 40 % and under half of the power.
    `slow`: the spells of 15 minutes and more (card, since, until): what a notice would have said. It is a record only: nobody is told (12-30: judged from a day of it first)."""
    f = run / "gpu_use.json"
    try:
        rec = json.loads(f.read_text())
    except (OSError, ValueError):
        rec = {}
    hour = time.strftime("%Y-%m-%d %H", time.localtime(t))
    for place, cards in seen.items():
        r = rec.setdefault(place, {"hours": {}, "now": {}, "slow": []})
        for i, v in cards.items():
            u, w = sum(x for x, _ in v) / len(v), [x for _, x in v if x is not None]
            w = sum(w) / len(w) if w else None
            slow = 0 < u < 40 and w is not None and w < 0.5
            h = r["hours"].setdefault(hour, [0, 0, 0, 0, 0, 0])
            for k, x in enumerate((1, u, not u, slow, w is not None, w or 0)):
                h[k] = round(h[k] + x, 2)
            k, o = str(i), r["now"].get(str(i))
            if not slow:
                r["now"].pop(k, None)
                continue
            if not o or t - o[1] > 3.5 * LOOK:
                o = [t, t]
            r["now"][k] = [o[0], t]
            if t - o[0] >= 3 * LOOK:
                r["slow"] = [x for x in r["slow"] if x[:2] != [k, int(o[0])]] + [[k, int(o[0]), int(t)]]
    tmp = run / f"gpu_use.json.{os.getpid()}"
    tmp.write_text(json.dumps(rec) + "\n")
    os.replace(tmp, f)


def use(hours: float) -> list:
    """The table of the project in the folder we are in, from the runs' records."""
    import lab
    cut, rows, slow, blind = time.time() - hours * 3600, {}, [], {}
    first = time.strftime("%Y-%m-%d %H", time.localtime(cut))
    for d in sorted(Path("experiments").glob("E-*")):
        for rid, x in lab.runs(d).items():
            if not lab.gpus(x):
                continue
            f = d / "runs" / rid.rsplit("-", 1)[-1] / "gpu_use.json"
            try:
                rec = json.loads(f.read_text())
            except (OSError, ValueError):
                end = x.get("end")                      # rows written by hand say "2026-12-20T01:53" or nothing
                if isinstance(end, (int, float)) and end > cut or lab.run_state(x)[0] == "live":
                    blind[d.name] = blind.get(d.name, 0) + 1
                continue
            for place, r in rec.items():
                w = "Slurm" if place.isdigit() else place
                for h, v in r["hours"].items():
                    if h >= first:
                        a = rows.setdefault((d.name, w), [0] * 6)
                        a[:] = [p + q for p, q in zip(a, v)]
                slow += [(s, e, f"{rid} on {w}{'' if w == 'Slurm' else f' card {i}'}") for i, s, e in r["slow"] if e > cut]
    out = [f"GPU use, last {hours:g} h: the cards our runs held, one look every {LOOK / 60:g} min (runs of a few minutes, arrays and jobs on several nodes are not seen). "
           "Slow = at work, but under 40 % utilization and half of the power; loading, CPU phases and latency measurements can be right as they are."]
    for (e, w), (n, u, z, s, k, p) in sorted(rows.items(), key=lambda x: -x[1][0]):
        out.append(f"{e} {w}: {n * LOOK / 3600:.1f} card-hours seen, mean utilization {u / n:.0f} %{f', power {100 * p / k:.0f} %' if k else ''}; did nothing {100 * z / n:.0f} %, slow {100 * s / n:.0f} % of them")
    out += [f"slow spell {time.strftime('%m-%d %H:%M', time.localtime(s))} to {time.strftime('%m-%d %H:%M', time.localtime(e))}: {what}" for s, e, what in sorted(slow)]
    out += ["no look on record: " + ", ".join(f"{e} {n} run(s)" for e, n in sorted(blind.items()))] if blind else []
    return out if rows or blind else out[:1] + ["nothing on record"]


def queue_free(names) -> dict:
    """{partition list as the probe names it: cards no job holds now, on nodes that take jobs}; None where Slurm does not answer. Not a promise of a start: others wait too."""
    out = {}
    for p in names:
        try:
            r = subprocess.run(["sinfo", "-h", "-N", "-p", p, "-O", "NodeHost:40,Gres:80,GresUsed:120,StateLong:30"], capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            out[p] = None
            continue
        n, nodes = lambda x: sum(int(k) for k in re.findall(r"gpu(?::[^:,()\s]+)?:(\d+)", x)), {}
        for ln in r.stdout.splitlines():
            if len(w := ln.split()) >= 4:                     # a node in two partitions is one node
                nodes[w[0]] = 0 if re.search(r"drain|down|fail|maint|reserv|unknown|not_resp|\*", w[-1]) else max(0, n(w[1]) - n(w[2]))
        out[p] = sum(nodes.values()) if r.returncode == 0 and nodes else None
    return out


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
    if a[:1] == ["use"] and len(a) < 3:
        print("\n".join(use(float(a[1]) if len(a) == 2 else 24)))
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
