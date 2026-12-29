#!/usr/bin/env python3
"""Machine-wide gate for model calls (Claude `-p`, `codex exec`) so many projects on one shared machine do not
overload it. No configuration: the limits follow the machine.

  python3 scripts/slots.py wait [--touch FILE]   block until a call may start (exit 0), then hold a 60 s reservation
  python3 scripts/slots.py status                one line: running calls (this project / machine), limits, load, memory

A call may start when all hold:
  - running calls of this user on the machine < cap = clamp(cores // 3, 8, 24)       (env RLOOP_MAX_CALLS)
  - running calls started from this project     < max(1, cap // 2)                 (env RLOOP_MAX_CALLS_PROJECT)
  - 1-minute load average                       < 0.7 x cores                      (env RLOOP_MAX_LOAD, a fraction)
    over it, a call still starts while the CPUs are measured < 70% busy (disk wait counts as busy): Linux load also counts
    processes stuck on a network file system (12-19: load 43 of 48 at 95% idle held two calls 14 min)
  - available memory                            >= min(16 GB, 10% of total)
  - this user's memory cgroup, when capped: unreclaimable use (anon, shmem, kernel less its reclaimable slab) + 512 MB for the new call
    <= 92% of memory.high / max (12-15: 80% held calls 50 min at 12.0 of 14 GB, mostly editor windows, GPUs idle);
    when no call of this user runs on the machine, one may start up to 97% (else every project stalls behind editors)
A call mostly waits on the network (12-12, 48 cores: ~0.8% CPU and ~280 MB each), so the load and memory checks,
not the count, protect the machine; cores // 8 (6 here) left calls waiting 25 min at load 2 of 48, and the old least
cap of 4 (2 a project) held 18 calls of one project in a small container in a day (12-19).
There is no limit on how many calls a project makes in a day; the gate only spaces them by what the machine can take.
--touch keeps FILE's modification time fresh while waiting (a waiting call's stream is not judged stalled).
"""
import glob
import os
import random
import sys
import time

CACHE = os.path.expanduser("~/.cache/rloop/slots")
CALL_MB = 512        # a call's own memory (~280 MB measured 12-12), doubled


def limits():
    cores = os.cpu_count() or 4
    cap = int(os.environ.get("RLOOP_MAX_CALLS") or max(8, min(24, cores // 3)))
    pcap = int(os.environ.get("RLOOP_MAX_CALLS_PROJECT") or max(1, cap // 2))
    load = float(os.environ.get("RLOOP_MAX_LOAD") or 0.7) * cores
    return cores, cap, pcap, load


def is_call(argv):
    """A model call process: claude -p, codex exec, agy -p, or gemini -p (not shells or wrappers naming them)."""
    if not argv:
        return False
    b = os.path.basename(argv[0])
    if b.startswith("claude"):
        return "-p" in argv or "--print" in argv
    if b.startswith("codex") or (b in ("node", "node.exe") and len(argv) > 1 and "codex" in os.path.basename(argv[1])):
        return "exec" in argv
    if b in ("agy", "agy.exe") or b.startswith("gemini") or (b in ("node", "node.exe") and len(argv) > 1 and "gemini" in os.path.basename(argv[1])):
        return "-p" in argv or "--print" in argv or "--prompt" in argv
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


def user_mem():
    """(unreclaimable MB, limit MB) of this user's memory cgroup (v2 memory.high, else memory.max), or None; of several limited levels
    (the slice of login_cap.sh inside the user's), the one with the least room.
    A login node often caps each user (12-14, 48 cores / 251 GB: 14 GB high for all of a user's processes, editor
    windows included); past it the kernel reclaims in a loop: 59% system CPU, load 68, every session stalled."""
    best = None
    try:
        rel = [ln.split(":", 2)[2].strip() for ln in open("/proc/self/cgroup") if ln.startswith("0::")][0]
        d = "/sys/fs/cgroup" + rel
        while d.rstrip("/") != "/sys/fs/cgroup":
            lim = None
            for name in ("memory.high", "memory.max"):
                try:
                    v = open(f"{d}/{name}").read().strip()
                except OSError:
                    continue
                if v != "max":
                    lim = int(v) // 2**20
                    break
            if lim:
                st = dict(ln.split() for ln in open(f"{d}/memory.stat"))
                used = (sum(int(st.get(k, 0)) for k in ("anon", "kernel", "shmem"))
                        - int(st.get("slab_reclaimable", 0))) // 2**20       # names of files read, dropped on demand (12-30: 4 GB held every call)
                if best is None or 0.92 * lim - used < 0.92 * best[1] - best[0]:
                    best = used, lim
            d = os.path.dirname(d)
    except (OSError, IndexError, ValueError):
        pass
    return best


def mem_ok():
    """Machine: available memory >= min(16 GB, 10%). User cgroup (when capped): unreclaimable use + the call <= 92%."""
    m = {}
    try:
        for ln in open("/proc/meminfo"):
            k, v = ln.split(":")
            m[k] = int(v.split()[0]) // 1024
    except OSError:
        return True, -1, None
    avail, total = m.get("MemAvailable", 0), m.get("MemTotal", 0)
    um = None if os.environ.get("KIT_NO_USER_MEM") else user_mem()      # tests: the editors' memory on this node is no test's business
    return (avail >= min(16 * 1024, total // 10) and (um is None or um[0] + CALL_MB <= 0.92 * um[1])), avail, um


def cpu_busy(seconds=2.0):
    """Share of CPU time not idle over a short sample; 1.0 when it cannot be read (then the load decides)."""
    def read():
        v = [int(x) for x in open("/proc/stat").readline().split()[1:9]]     # user nice system idle iowait irq softirq steal
        return v[3], sum(v)
    try:
        i0, t0 = read()
        time.sleep(seconds)
        i1, t1 = read()
        return 1 - (i1 - i0) / (t1 - t0)
    except (OSError, ValueError, IndexError, ZeroDivisionError):
        return 1.0


def check(root):
    cores, cap, pcap, maxload = limits()
    n, here = calls(root)
    rn, rhere = reservations(root)
    load = os.getloadavg()[0]
    ok_mem, avail, um = mem_ok()
    why = []
    if n + rn >= cap:
        why.append(f"{n + rn}/{cap} calls on the machine")
    if here + rhere >= pcap:
        why.append(f"{here + rhere}/{pcap} calls of this project")
    if load >= maxload:
        busy = cpu_busy()
        if busy >= min(0.7, maxload / cores):
            why.append(f"load {load:.0f} >= {maxload:.0f}, CPU {busy:.0%} busy")
    if not ok_mem and n + rn == 0 and um and avail >= 16 * 1024 and um[0] + CALL_MB < 0.97 * um[1]:
        ok_mem = True               # 12-15: nothing of ours runs, yet editors filled the cap: one call always may start
    if not ok_mem:
        why.append(f"memory {avail // 1024} GB available" + (f", this user {um[0] / 1024:.1f} of {um[1] / 1024:.0f} GB"
                                                            " (close editor windows / helpers you do not use)" if um else ""))
    return why, dict(n=n + rn, here=here + rhere, cap=cap, pcap=pcap, load=load, maxload=maxload, avail=avail, um=um)


def main():
    a = sys.argv[1:]
    root = os.getcwd()
    if not a or a[0] == "status":
        why, s = check(root)
        print(f"calls {s['here']} here / {s['n']} machine (limits {s['pcap']} / {s['cap']}); load {s['load']:.1f} "
              f"(limit {s['maxload']:.0f}); memory {s['avail'] // 1024} GB available"
              + (f", this user {s['um'][0] / 1024:.1f} of {s['um'][1] / 1024:.0f} GB" if s['um'] else "")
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
