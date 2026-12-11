#!/usr/bin/env python3
"""Machine-wide gate for model calls (Claude `-p`, `codex exec`) so many projects on one shared machine do not
overload it. No configuration: the limits follow the machine.

  python3 scripts/slots.py wait [--touch FILE]   block until a call may start (exit 0), then hold a 60 s reservation
  python3 scripts/slots.py status                one line: running calls (this project / machine), limits, load, memory

A call may start when all hold:
  - running calls of this user on the machine < cap = clamp(cores // 3, 4, 24)       (env RLOOP_MAX_CALLS)
  - running calls started from this project     < max(1, cap // 2)                 (env RLOOP_MAX_CALLS_PROJECT)
  - 1-minute load average                       < 0.5 x cores                      (env RLOOP_MAX_LOAD, a fraction)
  - available memory                            >= min(16 GB, 10% of total)
A call mostly waits on the network (12-12, 48 cores: ~0.8% CPU and ~280 MB each), so the load and memory checks,
not the count, protect the machine; cores // 8 (6 here) left calls waiting 25 min at load 2 of 48.
There is no limit on how many calls a project makes in a day; the gate only spaces them by what the machine can take.
--touch keeps FILE's modification time fresh while waiting (a waiting executor's stream is not judged stalled).
"""
import glob
import os
import random
import sys
import time

CACHE = os.path.expanduser("~/.cache/rloop/slots")


def limits():
    cores = os.cpu_count() or 4
    cap = int(os.environ.get("RLOOP_MAX_CALLS") or max(4, min(24, cores // 3)))
    pcap = int(os.environ.get("RLOOP_MAX_CALLS_PROJECT") or max(1, cap // 2))
    load = float(os.environ.get("RLOOP_MAX_LOAD") or 0.5) * cores
    return cores, cap, pcap, load


def is_call(argv):
    """A model call process: the claude binary with -p, or codex with exec (not shells or wrappers naming them)."""
    if not argv:
        return False
    b = os.path.basename(argv[0])
    if b.startswith("claude"):
        return "-p" in argv or "--print" in argv
    if b.startswith("codex") or (b in ("node", "node.exe") and len(argv) > 1 and "codex" in os.path.basename(argv[1])):
        return "exec" in argv
    return False


def calls(root):
    uid, procs = os.getuid(), {}
    for d in glob.glob("/proc/[0-9]*"):
        try:
            if os.stat(d).st_uid != uid:
                continue
            argv = open(d + "/cmdline", "rb").read().decode(errors="replace").split("\0")[:-1]
            ppid = int(open(d + "/stat").read().rsplit(")", 1)[1].split()[1])
            procs[int(d[6:])] = (argv, ppid, d)
        except (OSError, ValueError, IndexError):
            continue
    mine = {p for p, (a, _, _) in procs.items() if is_call(a)}
    top = [p for p in mine if procs[p][1] not in mine]          # a call that spawns a copy of itself counts once
    here = 0
    for p in top:
        try:
            cwd = os.readlink(procs[p][2] + "/cwd")
        except OSError:
            cwd = ""
        here += cwd == root or cwd.startswith(root + "/")
    return len(top), here


def reservations(root):
    os.makedirs(CACHE, exist_ok=True)
    n = here = 0
    for f in glob.glob(CACHE + "/*"):
        try:
            if time.time() - os.path.getmtime(f) > 60:
                os.remove(f)
                continue
            n += 1
            here += open(f).read().strip() == root
        except OSError:
            continue
    return n, here


def mem_ok():
    m = {}
    try:
        for ln in open("/proc/meminfo"):
            k, v = ln.split(":")
            m[k] = int(v.split()[0]) // 1024
    except OSError:
        return True, -1
    avail, total = m.get("MemAvailable", 0), m.get("MemTotal", 0)
    return avail >= min(16 * 1024, total // 10), avail


def check(root):
    cores, cap, pcap, maxload = limits()
    n, here = calls(root)
    rn, rhere = reservations(root)
    load = os.getloadavg()[0]
    ok_mem, avail = mem_ok()
    why = []
    if n + rn >= cap:
        why.append(f"{n + rn}/{cap} calls on the machine")
    if here + rhere >= pcap:
        why.append(f"{here + rhere}/{pcap} calls of this project")
    if load >= maxload:
        why.append(f"load {load:.0f} >= {maxload:.0f}")
    if not ok_mem:
        why.append(f"memory {avail // 1024} GB available")
    return why, dict(n=n + rn, here=here + rhere, cap=cap, pcap=pcap, load=load, maxload=maxload, avail=avail)


def main():
    a = sys.argv[1:]
    root = os.getcwd()
    if not a or a[0] == "status":
        why, s = check(root)
        print(f"calls {s['here']} here / {s['n']} machine (limits {s['pcap']} / {s['cap']}); load {s['load']:.1f} "
              f"(limit {s['maxload']:.0f}); memory {s['avail'] // 1024} GB available"
              + (f"; a new call waits: {', '.join(why)}" if why else "; a new call may start"))
        return 0
    touch = a[a.index("--touch") + 1] if "--touch" in a else ""
    import fcntl
    os.makedirs(CACHE, exist_ok=True)
    said = False
    while True:
        with open(CACHE + "/.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            why, _ = check(root)
            if not why:
                with open(f"{CACHE}/{os.getpid()}-{time.time():.0f}", "w") as f:
                    f.write(root)
                if said:
                    print("slot free, starting", file=sys.stderr)
                return 0
        if not said:
            print(f"waiting for a slot: {', '.join(why)}", file=sys.stderr)
            said = True
        if touch and os.path.exists(touch):
            os.utime(touch)
        time.sleep(15 + random.random() * 10)


if __name__ == "__main__":
    sys.exit(main())
