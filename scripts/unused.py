#!/usr/bin/env python3
"""Is a temporary file or folder still in use? Run before every delete in a cleanup script. Decides nothing else.

  python3 scripts/unused.py PATH...                 exit 0 = none of them is in use (safe to delete), 1 = one is
  python3 scripts/unused.py --ssh "<cmd>" PATH...   the same check on a server (cmd reaches it, e.g. "ssh gs15")

A path is in use (user 12-15: the hourly cleanup must never delete what something still reads or writes) when:
  - a process has a file under it open, or runs with its working directory under it;
  - anything under it changed in the last 30 minutes (a writer between opens, a job about to read it);
  - here only: a process's command line names it, or an open run (jobs.jsonl: log, end_file, cmd) or a live call
    (process/calls_running.txt) names a path under it or above it;
  - a row of process/keep.jsonl (`{"path", "for", "until", "added"}`: a file a later step needs, e.g. a checkpoint
    another experiment's next test reads; 12-18 an exact checkpoint was deleted by a cleanup) names a path under it or
    above it and has no `"released"` field. The consumer adds `"released": "<date, why>"` when it no longer needs it.
Each path in use prints one line `in use: <path> (<why>)`. When the check itself fails (no /proc, ssh down), the path
counts as in use: nothing is deleted on a guess.
"""
import glob
import json
import os
import re
import shlex
import subprocess
import sys
import time

RECENT_MIN = 30


def ancestors():
    out, p = set(), os.getpid()
    while p > 1:
        out.add(p)
        try:
            p = int(open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return out


def under(child: str, parent: str) -> bool:
    return child == parent or child.startswith(parent.rstrip("/") + "/")


def recent(p: str) -> bool:
    now = time.time()
    try:
        if now - os.lstat(p).st_mtime < RECENT_MIN * 60:
            return True
        if os.path.isdir(p) and not os.path.islink(p):
            for root, dirs, files in os.walk(p):
                for n in dirs + files:
                    try:
                        if now - os.lstat(os.path.join(root, n)).st_mtime < RECENT_MIN * 60:
                            return True
                    except OSError:
                        pass
    except OSError:
        return False
    return False


def record_paths() -> list:
    """Paths named by open runs and live calls of the project in the current folder."""
    out = []
    for f in glob.glob("experiments/*/jobs.jsonl"):
        last = {}
        try:
            for ln in open(f, errors="replace"):
                try:
                    x = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(x, dict) and x.get("run_id"):
                    last[x["run_id"]] = {**last.get(x["run_id"], {}), **x}
        except OSError:
            continue
        for x in last.values():
            if x.get("status") in (None, "running", "launched"):
                for k in ("log", "end_file", "cmd"):
                    out += re.findall(r"/[\w./-]+", str(x.get(k, "")))
    if os.path.exists("process/calls_running.txt"):
        for ln in open("process/calls_running.txt", errors="replace"):
            p = ln.split()
            if len(p) > 2:
                out.append(os.path.abspath(p[2]))
    return out


def kept() -> list:
    """(path, for, until) of process/keep.jsonl rows not released: files a later step needs."""
    out = []
    for ln in (open("process/keep.jsonl", errors="replace") if os.path.exists("process/keep.jsonl") else []):
        try:
            x = json.loads(ln)
        except ValueError:
            continue
        if isinstance(x, dict) and x.get("path") and not x.get("released"):
            out.append((os.path.abspath(os.path.expanduser(str(x["path"]))), x.get("for", "?"), x.get("until", "?")))
    return out


def local(paths) -> int:
    mine, uid, busy = ancestors(), os.getuid(), 0
    procs = []
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) in mine:
            continue
        try:
            if os.stat(f"/proc/{d}").st_uid != uid:
                continue
            procs.append(d)
        except OSError:
            pass
    recs, keep = record_paths(), kept()
    for raw in paths:
        p = os.path.abspath(raw)
        why = ""
        if recent(p):
            why = f"changed in the last {RECENT_MIN} min"
        for d in procs:
            if why:
                break
            try:
                if under(os.readlink(f"/proc/{d}/cwd"), p):
                    why = f"working directory of pid {d}"
                    break
                cmd = open(f"/proc/{d}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
                if p in cmd:
                    why = f"named by pid {d}: {cmd[:80]}"
                    break
                for fd in os.listdir(f"/proc/{d}/fd"):
                    try:
                        if under(os.readlink(f"/proc/{d}/fd/{fd}"), p):
                            why = f"open in pid {d}"
                            break
                    except OSError:
                        pass
            except OSError:
                continue
        if not why:
            r = next((r for r in recs if under(r, p) or (r.count("/") >= 3 and under(p, r))), "")
            if r:
                why = f"named by an open run or live call ({r})"
        if not why:
            k = next((k for k in keep if under(k[0], p) or under(p, k[0])), None)
            if k:
                why = f"kept for {k[1]} until {k[2]} (process/keep.jsonl)"
        if why:
            busy = 1
            print(f"in use: {raw} ({why})")
    return busy


REMOTE = r'''
busy=0
for p in "$@"; do
  p=${p%/}; why=""
  [ -e "$p" ] || continue
  [ -n "$(find "$p" -mmin -RECENT -print -quit 2>/dev/null)" ] && why="changed in the last RECENT min"
  if [ -z "$why" ]; then
    for d in /proc/[0-9]*; do
      [ -O "$d" ] || continue
      c=$(readlink "$d/cwd" 2>/dev/null); case "$c/" in "$p"/*) why="working directory of ${d#/proc/}"; break;; esac
      for f in "$d"/fd/*; do l=$(readlink "$f" 2>/dev/null) || continue
        case "$l" in "$p"|"$p"/*) why="open in ${d#/proc/}"; break 2;; esac; done
    done
  fi
  [ -n "$why" ] && { echo "in use: $p ($why)"; busy=1; }
done
exit $busy
'''.replace("RECENT", str(RECENT_MIN))


def remote(cmd: str, paths) -> int:
    argv = shlex.split(cmd) + ["bash -s -- " + " ".join(shlex.quote(p) for p in paths)]
    try:
        r = subprocess.run(argv, input=REMOTE, capture_output=True, text=True, timeout=120 + 60 * len(paths))
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"in use: {' '.join(paths)} (check failed: {e})")
        return 1
    print(r.stdout, end="")
    if r.returncode not in (0, 1):
        print(f"in use: {' '.join(paths)} (check failed: rc {r.returncode} {r.stderr.strip()[:120]})")
        return 1
    return r.returncode


def main(a) -> int:
    if a[:1] == ["--ssh"] and len(a) > 2:
        return remote(a[1], a[2:])
    if not a or a[0].startswith("-"):
        print(__doc__)
        return 2
    try:
        return local(a)
    except OSError as e:
        print(f"in use: {' '.join(a)} (check failed: {e})")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
