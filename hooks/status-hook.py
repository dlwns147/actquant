#!/usr/bin/env python3
"""The hourly status and the act lines of the hourly check in the project's session (user 12-21). User-level hook, installed by
scripts/install_hook.py (no per-project step):
  SessionStart: gives the session's Bash commands the login node's shared limit (env(): scripts/login_cap.sh, 12-22);
  SessionStart: in a project it asks Claude Code to watch <root>/process/status.txt (watchPaths);
  FileChanged:  when the hourly check rewrites it, its lines are shown to the user as a terminal notification (no model turn).
  --watch (async, asyncRewake; started at SessionStart and at every Stop, one per session): in the project's owning session
                (owned(): one per project, 12-21) waits for an act line of process/check_news.txt (act()) not yet given, then exits 2 with it, which Claude Code puts before the model at
                once: mid-turn, or by waking an idle session (12-21: the 03:45 reviews sat unanswered; the news reached only watch.py,
                which the researchers did not run). Each line once per session (~/.cache/rloop/watch/<host>-<session>.told); the
                watcher ends with its session. It runs the hook file as it is now: when the file changes it re-executes itself
                (12-21: the watchers started before 754e304 kept the old code and the per-session lock, so no session got ENDED / IDLE).
The project root is found as kit-hook.sh finds it: the session folder, its .kit-root file, or the one project up to 3 folders below."""
import glob
import json
import os
import shlex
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


def proj(cwd: str) -> str:
    """The project root of a session (one with process/: never the template's own templates/ folder)."""
    r = root(cwd)
    return r if r and os.path.isdir(os.path.join(r, "process")) else ""


def env() -> None:
    """Claude Code runs the lines of CLAUDE_ENV_FILE before every Bash command of the session, its agents' too: each command's shell first
    joins the user's limited slice on a capped login node. It never fails or prints; elsewhere login_cap.sh does nothing. The file is read
    once per Claude Code process: it holds from a start or resume on, compactions included; a running process never takes a new line (12-22)."""
    f, cap = os.environ.get("CLAUDE_ENV_FILE"), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "login_cap.sh")
    if not f or not os.path.isfile(cap):
        return
    ln = f"timeout 5 bash {shlex.quote(cap)} $$ > /dev/null 2>&1 < /dev/null || :\n"
    try:
        if not os.path.exists(f) or ln not in open(f).read():
            with open(f, "a") as o:
                o.write(ln)
    except OSError:
        pass


def act(ln: str) -> bool:
    """What needs the researcher (12-21): a review to choose or answer, a check owed, a run or call that ended, idleness, a maintenance
    failure lasting 6 h, full storage, CLAUDE.md lines the kit changed, a kit step only the researcher can do (KIT TO DO). A transient maintenance failure is the hourly check's own to retry (no line here)."""
    return ln.startswith(("REVIEW", "CHECK E-", "ENDED ", "IDLE ", "MAINT ", "storage over", "KIT RULES", "KIT TO DO")) and not ln.startswith("REVIEW FAILED")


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


LEASE_H = float(os.environ.get("KIT_OWNER_LEASE_H", "3"))


def alive(pid) -> bool:
    return str(pid).isdigit() and os.path.exists(f"/proc/{pid}")


def owned(r: str, sid: str, pid: int, claim: bool, give) -> str:
    """One session owns a project's act lines (12-21: two actquant sessions answered the same review with D1 and D2). The lease
    <root>/process/owner.json {host, sid, pid, renewed} is read, taken and used under one lock: the newest session opened by the user
    claims it (SessionStart startup / resume / clear, not a compaction); any session takes it when the owner's Claude Code process is gone
    (same host) or its lease was not renewed for LEASE_H hours (another host). Only the owner's watcher gives lines (give())."""
    import fcntl
    import socket
    host = socket.gethostname().split(".")[0]
    f = os.path.join(r, "process", "owner.json")
    try:
        with open(os.path.join(r, "process", "owner.lock"), "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                cur = json.load(open(f))
            except (OSError, ValueError):
                cur = {}
            mine = cur.get("sid") == sid and cur.get("host") == host
            gone = (not cur or (cur.get("host") == host and not alive(cur.get("pid")))
                    or time.time() - float(cur.get("renewed") or 0) > LEASE_H * 3600)
            if not (mine or claim or gone):
                return ""
            t = f"{f}.tmp{os.getpid()}"
            with open(t, "w") as o:
                json.dump({"host": host, "sid": sid, "pid": pid, "renewed": time.time()}, o)
            os.replace(t, f)
            return give()
    except OSError:
        return ""


def watch(e: dict) -> int:
    """One watcher per session (an flock held for its life); it ends with its session (its parent gone) or after giving news. Only the
    project's owning session gives news (owned())."""
    import fcntl
    import socket
    r = proj(e.get("cwd") or os.getcwd())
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
    cc = gp if gp > 1 and "claude" in (open(f"/proc/{gp}/cmdline", "rb").read().decode(errors="replace").lower()
                                       if os.path.exists(f"/proc/{gp}/cmdline") else "") else parent
    claim = (e.get("hook_event_name") == "SessionStart" and e.get("source", "startup") in ("startup", "resume", "clear")
             and not os.environ.get("KIT_WATCH_EVENT"))
    me = os.path.abspath(__file__)
    born = os.path.getmtime(me)
    while os.getppid() == parent and (gp <= 1 or os.path.exists(f"/proc/{gp}")):
        try:
            if os.path.getmtime(me) != born:            # the kit updated this hook: go on as the new code (same pid, lock re-taken)
                lk.close()
                os.environ["KIT_WATCH_EVENT"] = json.dumps(e)
                os.execv(sys.executable, [sys.executable, me, "--watch"])
        except OSError:
            pass
        msg = owned(r, sid, cc, claim, lambda: news(r, key + ".told"))
        claim = False
        if msg:
            print(msg, file=sys.stderr)
            return 2
        time.sleep(POLL_S)
    return 0


def main() -> int:
    if os.environ.get("KIT_NO_HOOK"):
        return 0
    try:
        e = json.loads(os.environ["KIT_WATCH_EVENT"]) if "--watch" in sys.argv[1:] and os.environ.get("KIT_WATCH_EVENT") else json.load(sys.stdin)
    except ValueError:
        return 0
    if "--watch" in sys.argv[1:]:
        return watch(e)
    ev = e.get("hook_event_name", "")
    if ev == "SessionStart":
        cwd = e.get("cwd") or os.getcwd()
        r = proj(cwd)
        if r or os.path.isfile(os.path.join(cwd, "UPGRADING.md")):       # a project's session, or the template's own
            env()
        if r:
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
