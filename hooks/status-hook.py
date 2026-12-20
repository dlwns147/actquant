#!/usr/bin/env python3
"""The hourly status and the act lines of the hourly check in the open lab session (user 12-21). User-level hook, installed by
scripts/install_hook.py (no per-project step):
  SessionStart: in a lab project (kit.json "mode": "lab") it asks Claude Code to watch <root>/process/status.txt (watchPaths);
  FileChanged:  when the hourly check rewrites it, its lines are shown to the user as a terminal notification (no model turn).
  --watch (async, asyncRewake; started at SessionStart and at every Stop, one per session): waits for an act line of
                process/check_news.txt (REVIEW, a FAIL) not yet given, then exits 2 with it, which Claude Code puts before the model at
                once: mid-turn, or by waking an idle session (12-21: the 03:45 reviews sat unanswered; the news reached only watch.py,
                which the researchers did not run). Each line once per session (~/.cache/rloop/watch/<host>-<session>.told); the
                watcher ends with its session.
The project root is found as kit-hook.sh finds it: the session folder, its .kit-root file, or the one project up to 3 folders below."""
import glob
import json
import os
import sys
import time

POLL_S = float(os.environ.get("KIT_STATUS_POLL_S", "30"))
LOCKS = os.path.join(os.path.expanduser("~"), ".cache", "rloop", "watch")


def root(cwd: str) -> str:
    if os.path.isfile(os.path.join(cwd, "CHARTER.md")):
        return cwd
    k = os.path.join(cwd, ".kit-root")
    if os.path.isfile(k):
        r = open(k).read().strip()
        return r if os.path.isabs(r) else os.path.normpath(os.path.join(cwd, r))
    found = {os.path.dirname(p) for d in ("*", "*/*", "*/*/*") for p in glob.glob(os.path.join(cwd, d, "CHARTER.md"))}
    return found.pop() if len(found) == 1 else ""


def act(ln: str) -> bool:
    return ln.startswith(("REVIEW", "CHECK ")) or "FAIL" in ln.split(":")[0]


def news(r: str, seen: str) -> str:
    """Act lines of process/check_news.txt (a review to answer, a failure) not yet given to this session, once each. Only the lines given
    are marked, whole (seen: the session's own file, so a dead session never takes a line from a live one); a partly written file loses
    nothing, it only delays."""
    f = os.path.join(r, "process", "check_news.txt")
    try:
        lines = [ln.strip() for ln in open(f, errors="replace").read().splitlines()[1:] if act(ln.strip())]
        told = set(open(seen).read().splitlines()) if os.path.exists(seen) else set()
    except OSError:
        return ""
    give, size = [], 0
    for ln in dict.fromkeys(lines):
        if ln in told:
            continue
        if give and size + min(len(ln), 1400) > 1400:
            break
        give.append(ln); size += min(len(ln), 1400)
    if not give:
        return ""
    try:
        t = f"{seen}.tmp{os.getpid()}"
        with open(t, "w") as o:
            o.write("\n".join(sorted((told & set(lines)) | set(give))) + "\n")
        os.replace(t, seen)
    except OSError:
        return ""
    return "From the hourly check (process/check_news.txt), act on it now, before going on:\n" + "\n".join(x[:1400] for x in give)


def lab_root(cwd: str) -> str:
    r = root(cwd)
    try:
        return r if r and json.load(open(os.path.join(r, "kit.json"))).get("mode") == "lab" else ""
    except (OSError, ValueError):
        return ""


def watch(e: dict) -> int:
    """One watcher per session (an flock held for its life); it ends with its session (its parent gone) or after giving news."""
    import fcntl
    import socket
    r = lab_root(e.get("cwd") or os.getcwd())
    if not r:
        return 0
    sid = "".join(c for c in str(e.get("session_id") or os.getppid()) if c.isalnum() or c in "-_")
    key = os.path.join(LOCKS, f"{socket.gethostname().split('.')[0]}-{sid}")
    os.makedirs(LOCKS, exist_ok=True)
    lk = open(key + ".lock", "a")
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return 0                                        # this session already has its watcher
    parent = os.getppid()
    try:                                                # the hook may run under a shell: its parent (Claude Code) counts too
        gp = int(open(f"/proc/{parent}/stat").read().rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        gp = 0
    while os.getppid() == parent and (gp <= 1 or os.path.exists(f"/proc/{gp}")):
        msg = news(r, key + ".told")
        if msg:
            print(msg, file=sys.stderr)
            return 2
        time.sleep(POLL_S)
    return 0


def main() -> int:
    if os.environ.get("KIT_NO_HOOK"):
        return 0
    try:
        e = json.load(sys.stdin)
    except ValueError:
        return 0
    if "--watch" in sys.argv[1:]:
        return watch(e)
    ev = e.get("hook_event_name", "")
    if ev == "SessionStart":
        r = root(e.get("cwd") or os.getcwd())
        try:
            lab = r and json.load(open(os.path.join(r, "kit.json"))).get("mode") == "lab"
        except (OSError, ValueError):
            lab = False
        if lab:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart",
                                                     "watchPaths": [os.path.join(os.path.abspath(r), "process", "status.txt")]}}))
    elif ev == "FileChanged":
        f = e.get("file_path", "")
        if os.path.basename(f) == "status.txt" and e.get("event") != "unlink" and os.path.isfile(f):
            t = open(f, errors="replace").read().strip()
            if t:
                print(json.dumps({"systemMessage": t[:600]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
