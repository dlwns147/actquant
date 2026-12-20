#!/usr/bin/env python3
"""Wake a PI session whose watch died (issue 261211-0448: a Claude Code restart kills the armed background watch and
nothing re-arms it; the resumed session slept 11 h with idle GPUs). Makes no decision: it only starts a PI turn.

  python3 scripts/wake.py tick [--idle-min 45] [--dry]      run by cron every 15 min (install_hook.py adds the line)
  python3 scripts/wake.py list                              registered projects and their state

Projects register themselves: the user-level hook (hooks/kit-hook.sh) appends "<root>\t<session folder>" to
~/.cache/rloop/wake/roots.txt at every interactive session start. A tick wakes a project only when all hold:
  - no live watch.py or issue.py wait runs in its root (the session's own wake still works);
  - its newest session transcript (~/.claude/projects/<folder>/*.jsonl) is older than --idle-min (nobody works);
  - no wake turn of it still runs; kit.json does not say "wake": false.
A lab project (kit.json "mode": "lab") is never woken here: its session's watcher (hooks/status-hook.py) does that.
It then starts `claude -p --continue <PROMPT>` in the session folder (detached, log in ~/.cache/rloop/wake/), so the
turn has the PI's context. The turn runs the full hourly.py, acts on it and ends; the next tick comes from cron.

Every tick also appends one line on this user's load here to ~/.cache/rloop/node/<host>.jsonl (7 days kept): CPU,
memory, limits reached, processes by kind with their age. Nothing prints it; it is read when a login node stalls or
refuses the user (12-18: 155 old processes were ended by the admin and no record said which limit had been reached).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

DIR = Path(os.environ.get("KIT_WAKE_DIR", Path.home() / ".cache" / "rloop" / "wake"))
PROMPT = ("Wake (scripts/wake.py, from cron): no watch ran for this project and the session was idle for "
          "{idle} min, so its background watch died (client restart?). Run `python3 scripts/hourly.py` now and act "
          "on what it finds (PROCESS.md \"Regular check\": ended runs, idle lanes, inbox, kit to-do, owed reviews). Do not arm a background watch: this turn ends and nothing "
          "reads it; the next wake comes from cron while no interactive session runs a watch.")


def roots() -> dict:
    """{root: session folder}, the last registration of each root wins."""
    out = {}
    f = DIR / "roots.txt"
    for ln in (f.read_text().splitlines() if f.exists() else []):
        r, _, cwd = ln.partition("\t")
        if r and os.path.isfile(os.path.join(r, "CHARTER.md")):
            out[r] = cwd or r
    return out


def cwds() -> list[tuple[int, list[str], str]]:
    out, uid = [], os.getuid()
    for d in glob.glob("/proc/[0-9]*"):
        try:
            if os.stat(d).st_uid != uid:
                continue
            argv = open(d + "/cmdline", "rb").read().decode(errors="replace").split("\0")[:-1]
            out.append((int(d[6:]), argv, os.readlink(d + "/cwd")))
        except (OSError, ValueError):
            continue
    return out


def watching(root: str, ps) -> bool:
    """A live watch.py / issue.py wait whose working folder is the root (or below it)."""
    for pid, argv, cwd in ps:
        a = " ".join(argv)
        if ("watch.py" in a or ("issue.py" in a and "wait" in argv)) and "--now" not in argv \
                and (cwd == root or cwd.startswith(root + "/")) and not detached(pid):
            return True
    return False


def detached(pid: int) -> bool:
    """Output thrown away (nohup ... >/dev/null &): its exit wakes no session (12-14: two PIs armed this way and
    reacted only at the scheduled check)."""
    try:
        return os.readlink(f"/proc/{pid}/fd/1") == "/dev/null"
    except OSError:
        return False


def idle_min(cwd: str):
    """Minutes since the newest transcript of sessions opened at cwd changed (None: no transcript)."""
    d = Path.home() / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", cwd)
    ts = [p.stat().st_mtime for p in d.glob("*.jsonl")] if d.is_dir() else []
    return (time.time() - max(ts)) / 60 if ts else None


def slug(root: str) -> str:
    return root.strip("/").replace("/", "_")


def running(root: str) -> bool:
    f = DIR / f"{slug(root)}.pid"
    try:
        pid = int(f.read_text().split()[0])
        os.kill(pid, 0)
        return True
    except (OSError, ValueError, IndexError):
        return False


def enabled(root: str) -> bool:
    try:
        return json.loads(Path(root, "kit.json").read_text()).get("wake", True) is not False
    except (OSError, ValueError):
        return True


def claude() -> str:
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("kit_sites", Path(__file__).with_name("sites.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m.claude_found()
    except Exception:  # noqa: BLE001
        return ""


def state(root, cwd, ps, idle):
    if not enabled(root):
        return "off (kit.json wake: false)"
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import lab
    if lab.mode(root) == "lab":       # lab: the session's own watcher (hooks/status-hook.py) wakes it on news; a headless
        return "lab (no cron turn)"   # cron turn ran the PI's regular check without its permissions (qtopics 12-21 06:01)
    if watching(root, ps):
        return "watched"
    if running(root):
        return "wake turn running"
    m = idle_min(cwd)
    if m is not None and m < idle:
        return f"active ({m:.0f} min ago)"
    return "wake"


MAINT_MIN = 60
LOCK_MIN = 30


def maint_due(root: str) -> bool:
    """The hourly check is owed: kit.json does not say wake: false and the root's own clock (process/maint_stamp, written when a check
    starts) is older than an hour or missing. Watched or not: this tick is its only owner (user 12-20, Codex review: lab researchers never
    ran watch.py, so the check inside the wait never ran)."""
    if not enabled(root) or not os.path.isdir(os.path.join(root, "process")):
        return False
    f = os.path.join(root, "process", "maint_stamp")
    return not os.path.exists(f) or time.time() - os.path.getmtime(f) >= MAINT_MIN * 60 - 120  # slack under the 15-min cron: a stamp from the tick 60 min ago is due (issue 261221-0043)


def maint_lock(root: str) -> bool:
    """One check per root at a time, across machines that share the folder: process/maint.lock made exclusively (host, pid, time);
    one older than LOCK_MIN is stale. Then the due time is checked again and the clock set."""
    lk = os.path.join(root, "process", "maint.lock")
    try:
        if os.path.exists(lk) and time.time() - os.path.getmtime(lk) > LOCK_MIN * 60:
            os.unlink(lk)
        fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except OSError:
        return False
    os.write(fd, f"{os.uname().nodename} {os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
    os.close(fd)
    if not maint_due(root):
        os.unlink(lk)
        return False
    Path(root, "process", "maint_stamp").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    return True


def maintain(root: str) -> int:
    """The project's own kit_sync first (an old project gets an hourly.py that has --maint), then a fresh hourly.py --maint if it has
    it; detached, low priority; the lock goes when it ends."""
    DIR.mkdir(parents=True, exist_ok=True)
    log = open(DIR / f"{slug(root)}.maint.log", "a")
    log.write(f"\n=== maint {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    log.flush()
    sh = ("timeout 300 python3 scripts/kit_sync.py --auto; "
          "if grep -q -- --maint scripts/hourly.py; then timeout 900 python3 scripts/hourly.py --maint; "
          "else echo 'hourly.py has no --maint yet (kit not synced): nothing else this hour'; fi; rm -f process/maint.lock")
    p = subprocess.Popen(["nice", "-n", "10", "bash", "-c", sh], cwd=root, stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True, env={**os.environ, "KIT_NO_HOOK": "1"})
    return p.pid


def tick(idle: int, dry: bool) -> int:
    if not dry:
        try:
            node_log()
        except Exception as e:                         # noqa: BLE001  the record never stops a wake
            print(f"node log failed: {e}")
    for root in roots():
        if maint_due(root):
            if dry:
                print(f"{root}: would run the hourly check")
            elif maint_lock(root):
                print(f"{root}: hourly check (pid {maintain(root)})")
    ps = cwds()
    for root, cwd in roots().items():
        s = state(root, cwd, ps, idle)
        if s != "wake":
            continue
        exe = claude()
        if not exe:
            print(f"{root}: no claude binary found")
            continue
        if dry:
            print(f"{root}: would wake in {cwd}")
            continue
        DIR.mkdir(parents=True, exist_ok=True)
        log = open(DIR / f"{slug(root)}.log", "a")
        log.write(f"\n=== wake {time.strftime('%Y-%m-%d %H:%M:%S')} in {cwd}\n")
        log.flush()
        p = subprocess.Popen([exe, "-p", "--continue", PROMPT.format(idle=idle)], cwd=cwd, stdout=log,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        (DIR / f"{slug(root)}.pid").write_text(f"{p.pid}\n")
        print(f"{root}: woke (pid {p.pid})")
    return 0


def kind(argv) -> str:
    s, b = " ".join(argv), os.path.basename(argv[0].split(":")[0]) if argv else ""   # "ssh: <socket> [mux]"
    if "-server/extensions/" in s:                      # an editor's remote extension (a chat window, its helper)
        return "editor extension"
    if re.search(r"/\.[\w-]*-server/", s):
        return "editor server"
    if b.startswith("claude") and ("-p" in argv or "--print" in argv) or ("codex" in s and "exec" in argv):
        return "model call"
    if b in ("bash", "sh", "sleep") and len(argv) <= 2:
        return "bare shell"
    return b.lstrip("-")[:20] or "?"


def node_log(keep_days: int = 7) -> None:
    """One line of this user's load on this machine, from /proc and the user's cgroup. Records only."""
    uid, page, tck = os.getuid(), os.sysconf("SC_PAGE_SIZE"), os.sysconf("SC_CLK_TCK")
    up = float(open("/proc/uptime").read().split()[0])
    kinds: dict = {}
    for d in glob.glob("/proc/[0-9]*"):
        try:
            if os.stat(d).st_uid != uid:
                continue
            argv = open(d + "/cmdline", "rb").read().decode(errors="replace").split("\0")[:-1]
            st = open(d + "/stat").read().rsplit(")", 1)[1].split()
            rss = int(open(d + "/statm").read().split()[1]) * page
        except (OSError, ValueError, IndexError):
            continue
        k = kinds.setdefault(kind(argv), {"n": 0, "orphans": 0, "rss_mb": 0, "cpu_min": 0, "oldest_h": 0})
        k["n"] += 1
        k["orphans"] += st[1] == "1"
        k["rss_mb"] += rss // 2 ** 20
        k["cpu_min"] = round(k["cpu_min"] + (int(st[11]) + int(st[12])) / tck / 60, 1)
        k["oldest_h"] = max(k["oldest_h"], round((up - int(st[19]) / tck) / 3600, 1))
    row = {"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "epoch": int(time.time()), "load1": os.getloadavg()[0],
           "procs": sum(k["n"] for k in kinds.values()), "kinds": kinds}
    cg = Path(f"/sys/fs/cgroup/user.slice/user-{uid}.slice")
    for f in ("cpu.max", "memory.current", "memory.high", "memory.max", "pids.current", "pids.max"):
        try:
            row[f] = (cg / f).read_text().strip()
        except OSError:
            pass
    for f, want in (("cpu.stat", ("usage_usec", "nr_throttled", "throttled_usec")), ("memory.events", ("high", "max", "oom_kill")),
                    ("memory.stat", ("anon", "file", "kernel", "slab_reclaimable"))):
        try:
            v = dict(ln.split()[:2] for ln in (cg / f).read_text().splitlines())
            row[f] = {w: int(v[w]) for w in want if w in v}
        except (OSError, ValueError):
            pass
    for f in ("cpu.pressure", "memory.pressure"):
        try:
            row[f] = (cg / f).read_text().splitlines()[0]
        except (OSError, IndexError):
            pass
    out = DIR.parent / "node" / (os.uname().nodename.split(".")[0] + ".jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    old = out.read_text().splitlines() if out.exists() else []
    keep = [ln for ln in old if int((re.search(r'"epoch": (\d+)', ln) or [0, 0])[1]) > time.time() - keep_days * 86400]
    tmp = out.with_suffix(".tmp")
    tmp.write_text("\n".join(keep + [json.dumps(row)]) + "\n")
    tmp.replace(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tick", "list", "loop"])
    ap.add_argument("--idle-min", type=int, default=45)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        ps = cwds()
        for root, cwd in roots().items():
            print(f"{root} ({cwd}): {state(root, cwd, ps, a.idle_min)}")
        return 0
    if a.cmd == "loop":
        return loop(a.idle_min)
    return tick(a.idle_min, a.dry)


def loop(idle: int) -> int:
    """Where cron does not work (containers): tick every 15 min for as long as the machine runs. One per machine: a
    second start finds the lock held and exits. install_hook.py --machine starts it at every session start."""
    import fcntl
    DIR.mkdir(parents=True, exist_ok=True)
    lock = open(DIR / "loop.lock", "a+")             # never "w": a second start would empty the live loop's pid (261217-2324)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return 0
    lock.seek(0)
    lock.truncate()
    lock.write(f"{os.getpid()}\n")
    lock.flush()
    while True:
        try:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "tick", "--idle-min", str(idle)], timeout=600)   # the newest wake.py each tick
        except Exception as e:                         # noqa: BLE001  a bad tick never ends the loop
            print(f"tick failed: {e}", flush=True)
        sys.stdout.flush()
        time.sleep(900)


if __name__ == "__main__":
    sys.exit(main())
