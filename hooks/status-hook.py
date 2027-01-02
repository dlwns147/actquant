#!/usr/bin/env python3
"""The hourly status and the act lines of the hourly check in the project's session (user 12-21). User-level hook, installed by
scripts/install_hook.py (no per-project step):
  SessionStart: gives the session's Bash commands the login node's shared limit (env(): scripts/login_cap.sh, 12-22);
  SessionStart: in a project it asks Claude Code to watch <root>/process/status.txt (watchPaths);
  FileChanged:  when the hourly check rewrites it, its lines are shown to the user as a terminal notification (no model turn).
  --watch (async, asyncRewake; started at every Stop, one per session, never at SessionStart: a session just opened or cleared does
                nothing before the user's first message, user 12-22): in the project's owning session, and in that of a track (owned(): one each, 12-21, 12-26), waits for an act line of process/check_news.txt (act()) not yet given, then exits 2 with it, which Claude Code puts before the model at
                once: mid-turn, or by waking an idle session (12-21: the 03:45 reviews sat unanswered; the news reached only watch.py,
                which the researchers did not run). Each line once per session (~/.cache/rloop/watch/<host>-<session>.told); the
                watcher ends with its session. It runs the hook file as it is now: when the file changes it re-executes itself
                (12-21: the watchers started before 754e304 kept the old code and the per-session lock, so no session got ENDED / IDLE).
The project root is found as kit-hook.sh finds it: the session folder, its .kit-root file, or the one project up to 3 folders below."""
import glob
import json
import os
import re
import shlex
import subprocess
import sys
import time

QUIET = "[확인 필요]"                                      # how hourly.unheard starts its line, the first of a project's status.txt
POLL_S = float(os.environ.get("KIT_STATUS_POLL_S", "30"))
HOLD_S = float(os.environ.get("KIT_ENDED_HOLD_S", "180"))   # runs that end within about three minutes wake the session once (user 12-31; replay in work/1231-usage2)
IDLE_S = float(os.environ.get("KIT_PARTNER_HOLD_S", "1800"))   # a partner answer that can wait never wakes an idle session alone before this (user 01-02: 65 such wakes a day; work/0102-tell)
WHOLE = int(os.environ.get("KIT_NEWS_WHOLE", "60000"))      # characters of answers and readings given with one wake (66,000 reached a session whole, 01-02)
READ_S = float(os.environ.get("KIT_NEWS_READ_S", "60"))      # for the logs of all runs of one wake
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


def here(e: dict) -> str:
    """The project of a hook event: from the folder the session was opened at, like kit-hook.sh; the event's own cwd moves with the session's commands
    (12-24: a turn of qtopics ended in experiments/E-0572/code, no project was found there and its researcher got nothing for seven hours). That cwd
    counts only where the opened folder has no project."""
    return proj(os.environ.get("CLAUDE_PROJECT_DIR") or "") or proj(e.get("cwd") or os.getcwd())


def env(r: str = "") -> None:
    """Claude Code runs the lines of CLAUDE_ENV_FILE before every Bash command of the session, its agents' too: each command's shell first
    joins the user's limited slice on a capped login node; in a project `sbatch` is the kit's (scripts/slurm/sbatch: no job on the project's disk, 12-27). It never fails or prints; elsewhere login_cap.sh does nothing. The file is read
    once per Claude Code process: it holds from a start or resume on, compactions included; a running process never takes a new line (12-22)."""
    f, sc = os.environ.get("CLAUDE_ENV_FILE"), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
    cap, sb = os.path.join(sc, "login_cap.sh"), os.path.join(sc, "slurm")
    if not f or not os.path.isfile(cap):
        return
    ln = f"timeout 5 bash {shlex.quote(cap)} $$ > /dev/null 2>&1 < /dev/null || :\n"
    if r and os.path.isfile(os.path.join(sb, "sbatch")):
        ln += f"export KIT_ROOT={shlex.quote(r)}; case $PATH in {shlex.quote(sb)}:*) ;; *) PATH={shlex.quote(sb)}:$PATH;; esac\n"
    try:
        if not os.path.exists(f) or ln not in open(f).read():
            with open(f, "a") as o:
                o.write(ln)
    except OSError:
        pass


def room() -> None:
    """The memory left to the kit's commands on a capped login node, set anew at every look: what the editors hold comes first (login_cap.sh --renew; 01-02: a fixed share let a reading of 3.4 GB stop every window for two hours)."""
    try:
        subprocess.run(["bash", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "login_cap.sh"), "--renew"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.SubprocessError):
        pass


def act(ln: str) -> bool:
    """What needs the researcher (12-21): a review to choose or answer, a check owed, a run or call that ended, idleness, a job whose GPUs do nothing, a word from the project's other session, a maintenance
    failure lasting 6 h, full storage, CLAUDE.md lines the kit changed, a kit step only the researcher can do (KIT TO DO). A transient maintenance failure is the hourly check's own to retry (no line here)."""
    return ln.startswith(("REVIEW", "CHECK E-", "ENDED ", "IDLE ", "TOLD ", "GPU IDLE ", "GPU LOSS ", "GPU WAIT ", "MAINT ", "storage over", "KIT RULES", "KIT TO DO")) and not ln.startswith("REVIEW FAILED")


def idle(f: str) -> bool:
    """Whether the session of this transcript has ended its turn: its last message is an answer that ended one. Not known: no, and nothing is held for it."""
    try:
        with open(f, "rb") as h:
            h.seek(max(0, os.path.getsize(f) - 4_000_000))
            tail = h.read().splitlines()
    except (OSError, TypeError):
        return False
    for ln in reversed(tail):
        if b'"type":"user"' in ln or b'"type":"assistant"' in ln:
            try:
                x = json.loads(ln)
            except ValueError:
                continue
            if x.get("type") in ("user", "assistant") and not x.get("isSidechain"):
                return x["type"] == "assistant" and (x.get("message") or {}).get("stop_reason") == "end_turn"
    return False


def soon(lines: list, f: str = "") -> bool:
    """Whether all these lines can wait for what comes beside them: runs that ended well (or were withdrawn) HOLD_S from their own time; partner answers that can wait IDLE_S while the session
    (its transcript f) is idle, where they would wake it alone, and not at all while it works: they come in on a turn that runs anyway, before what it launches next. The first line whose time is up gives them all; so does any other act line
    (a failure, an answer that cannot wait or that a run waits for) and a date ahead of now (the turn of the year)."""
    still = None
    for ln in lines:
        p = re.match(r"ENDED \S+ \S+ partner E-\d+ p\d+ \(can wait\)", ln)
        if not p and (not re.match(r"ENDED \S+ \S+ E-", ln) or re.search(r"\b(?:failed|unknown|FAILED)\b|rc=(?!0\b|None)", ln)):
            return False
        try:
            age = time.time() - time.mktime(time.strptime(f"{time.localtime().tm_year}-{ln[6:17]}", "%Y-%m-%d %H:%M"))
        except ValueError:
            return False
        if p and still is None:
            still = idle(f)
        if not 0 <= age < (HOLD_S if not p else IDLE_S if still else 0):
            return False
    return bool(lines)


def tracks(r: str) -> dict:
    """{name: {"exps", "since"}} of process/tracks.json: directions of work the user gave to a session of their own (user 12-26; scripts/lab.py track).
    An investigation in none is the lead's (the session of process/owner.json)."""
    try:
        t = json.load(open(os.path.join(r, "process", "tracks.json")))
        return t if isinstance(t, dict) else {}
    except (OSError, ValueError):
        return {}


def to(ts: dict, ln: str) -> str:
    """Whose an act line is: a track's name, "" the lead's, "*" everybody's. From the line's own subject, never from an id its text mentions."""
    if ln.startswith("KIT RULES"):
        return "*"
    m = re.match(r"(?:TOLD|IDLE|ENDED \d\d-\d\d \d\d:\d\d prior new k\d+) \[track ([\w-]+)\]", ln)
    if m:
        return m.group(1) if m.group(1) in ts else "" if not ln.startswith("TOLD") else "-"      # words to a track that has ended: nobody's
    m = re.match(r"(?:ENDED \d\d-\d\d \d\d:\d\d (?:[a-z]+ )?|CHECK |GPU IDLE |GPU LOSS |GPU WAIT )(E-\d+)", ln)
    return next((n for n, t in ts.items() if m and m.group(1) in t.get("exps", [])), "")


def named(r: str, ln: str) -> list:
    """What an act line is about, in its order: the files of the answers it says to read, and [E, rK] for each run it says has ended."""
    e = re.match(r"(?:ENDED \S+ \S+ (?:[a-z]+ )?|CHECK )(E-\d+)", ln)
    d, out = os.path.join("experiments", e.group(1)) if e else "", []
    for p in re.findall(r"(?<![\w./-])((?:experiments/E-\d+/|process/)?(?:partner/p|ideas/i|prior/k|review/)[\w/*-]+(?:\.\w+)?\.md)\b", ln):
        out += sorted(glob.glob(os.path.join(r, p))) or (sorted(glob.glob(os.path.join(r, d, p))) if d else [])
    if m := re.match(r"ENDED \S+ \S+ E-\d+(?:-(r\d+) | \d+ runs launched together \(([^)]*)\)(?:, done so far: ([^;]*);)?)", ln):
        for a, b in re.findall(r"r(\d+)(?:-r(\d+))?", m.group(1) or m.group(3) or m.group(2)):
            out += [(e.group(1), f"r{k}") for k in range(int(a), int(b or a) + 1)]
    return out


def whole(r: str, msg: str) -> str:
    """A wake's lines and, under them, the texts they are about: each whole, or, when it does not fit any more, its path alone (01-02: 303 of 438 wakes began with a call, over the whole context, that only
    opened what the line named). A run's text is what `lab.py readout` finds in its folder and logs, made here: no run's end and no GPU waits for it. Whatever fails here, the lines are given."""
    try:
        lines = msg.splitlines()
        lines = [ln for k, ln in enumerate(lines) if not (k + 1 < len(lines) and lines[k + 1].startswith("  (track "))]      # a track's without a session: its research waits
        out, size, rest, end = [], 0, [], time.time() + READ_S
        for x in dict.fromkeys(x for ln in lines for x in named(r, ln)):
            if isinstance(x, tuple):
                p = f"experiments/{x[0]}/runs/{x[1]}/"
                try:
                    c = subprocess.run([sys.executable, "scripts/lab.py", "readout", *x], cwd=r, capture_output=True, text=True, errors="replace", timeout=max(0.1, end - time.time()))
                    t = c.stdout if c.returncode == 0 else ""          # a project's lab.py older than this hook, until its next hourly sync
                except subprocess.TimeoutExpired:
                    t = " " * (WHOLE + 1)
            else:
                p = os.path.relpath(x, r)
                with open(x, encoding="utf-8", errors="replace") as f:
                    t = f.read(WHOLE + 1)
            if size + len(t) > WHOLE:
                rest.append(p)
            elif t.strip():
                out.append(f"\n===== {p} ({'for its reader; the rest is in its logs' if isinstance(x, tuple) else 'whole, to its END line: no need to open it'})\n{t.strip()}\n===== END {p}"); size += len(t)
        return msg + "\n" + "\n".join(out) + (f"\n\nNot given here, open them: {' '.join(rest)}" if rest else "")
    except Exception:                                                                        # noqa: BLE001
        return msg


def news(r: str, seen: str, who: set, chat: str = "") -> str:
    """Act lines of process/check_news.txt (a review to answer, a failure) not yet given to this session, once each: those of its roles (`who`:
    "" the lead, a track's name, STAND the lead's while it has no session); the lead also gets those of a track that has no session, but not the words
    said to it, and the other way round. Only the lines given
    are marked, whole (seen: the session's own file, so a dead session never takes a line from a live one); a partly written file loses
    nothing, it only delays."""
    f = os.path.join(r, "process", "check_news.txt")
    try:
        ts, lost = tracks(r), {}
        lines, rest = [], []
        for ln in (x.strip() for x in open(f, errors="replace").read().splitlines()[1:]):
            t = to(ts, ln) if act(ln) else None
            if t is not None and (t == "*" or t in who):
                lines.append(ln)
            elif t == "" and STAND in who and not ln.startswith(("TOLD", "IDLE since")):
                lines.append(ln)
                lost[ln] = ""
            elif t and t in ts and who & {"", STAND} and not ln.startswith(("TOLD", "IDLE")) and not lives(lease(track_file(r, t))):
                lines.append(ln)
                lost[ln] = t
            else:
                rest.append(ln)
        told = set(open(seen).read().splitlines()) if os.path.exists(seen) else set()
        gone = (told & set(rest)) - set(lines)            # given to this session while it stood in, another's now: said again if it comes back here unanswered
        if gone:
            told -= gone
            with open(f"{seen}.tmp{os.getpid()}", "w") as o:
                o.write("\n".join(sorted(told)) + "\n")
            os.replace(f"{seen}.tmp{os.getpid()}", seen)
    except OSError:
        return ""
    give, size = [], 0
    for ln in dict.fromkeys(lines):
        if ln in told:
            continue
        if give and size + len(ln) > 8000:        # the rest at the next turn end, whole
            break
        give.append(ln); size += len(ln)
    if not give or soon([ln for ln in dict.fromkeys(lines) if ln not in told], chat):
        return ""
    try:
        t = f"{seen}.tmp{os.getpid()}"
        with open(t, "w") as o:
            o.write("\n".join(sorted((told & set(lines)) | set(give))) + "\n")
        os.replace(t, seen)
    except OSError:
        return ""
    return "From the hourly check (process/check_news.txt), act on it now, before going on:\n" + "\n".join(
        ln + ("" if ln not in lost else f"\n  (track {lost[ln]} has no session now: write this in the notebook and tell the user; its research waits for its session)" if lost[ln] else
              "\n  (the project's lead has no session now: this is yours to answer until one is open again; its own research waits)") for ln in give)


def quiet(own: str) -> list:
    """The QUIET lines of the other registered projects (their own hourly check wrote them, within two hours): the user may be at work in another
    window (12-25: 14 h). Shown to the user only, copied into no file."""
    out = []
    try:
        roots = {os.path.realpath(ln.split("\t")[0]) for ln in open(os.path.join(os.environ.get("KIT_WAKE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "rloop", "wake"), "roots.txt")) if ln.strip()}
    except OSError:
        return out
    for r in sorted(roots - {os.path.realpath(own)}):
        f = os.path.join(r, "process", "status.txt")
        try:
            ln = open(f, errors="replace").readline().strip()
            if ln.startswith(QUIET) and time.time() - os.path.getmtime(f) < 7800:
                out.append(ln)
        except OSError:
            pass
    return out


LEASE_H = float(os.environ.get("KIT_OWNER_LEASE_H", "3"))
AWAY_S = float(os.environ.get("KIT_AWAY_S", "600"))           # a lead gone for less is only opening its window again
STAND, STAND_H = "=", float(os.environ.get("KIT_STAND_H", "1"))


def born_at(pid) -> str:
    """The start time of a process ("" when it is gone): a pid used again by another process is not the same one."""
    try:
        return open(f"/proc/{int(pid)}/stat").read().rsplit(")", 1)[1].split()[19]
    except (OSError, ValueError, TypeError, IndexError):
        return ""


def cc_pid() -> int:
    """The Claude Code process this hook runs under (its parent, or the parent of the shell between them)."""
    if os.environ.get("KIT_CC_PID"):                    # tests: several sessions under one parent
        return int(os.environ["KIT_CC_PID"])
    parent = os.getppid()
    try:
        if "claude" in open(f"/proc/{parent}/comm").read().lower():
            return parent
        gp = int(open(f"/proc/{parent}/stat").read().rsplit(")", 1)[1].split()[1])
        return gp if gp > 1 and "claude" in open(f"/proc/{gp}/comm").read().lower() else parent
    except (OSError, ValueError, IndexError):
        return parent


def clean(sid) -> str:
    return "".join(c for c in str(sid or "") if c.isalnum() or c in "-_")


def current(pid: int, sid: str = "") -> str:
    """"<session> <time>" a Claude Code process shows now: written at every start, clear and resume (sid given), read by the watchers. A
    watcher ends when it changes: the session was left, or left and resumed, and waits for the user's message again (12-22)."""
    import socket
    f = os.path.join(LOCKS, f"{socket.gethostname().split('.')[0]}-pid{pid}.sid")
    try:
        if sid:
            os.makedirs(LOCKS, exist_ok=True)
            with open(f + ".tmp", "w") as o:
                o.write(f"{sid} {time.time()}")
            os.replace(f + ".tmp", f)
            return sid
        return open(f).read().strip()
    except OSError:
        return ""


def session_pid() -> int:
    """The Claude Code process above this one, however many shells between them; 0 when there is none (cron, a run that outlived its session)."""
    pid = os.environ.get("KIT_CC_PID") or os.environ.get("CLAUDE_PID") or ""
    if pid:
        return int(pid) if pid.isdigit() and born_at(pid) else 0
    p = os.getppid()
    try:
        while p > 1:
            if "claude" in open(f"/proc/{p}/comm").read().lower():
                return p
            p = int(open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return 0


def lease(f: str) -> dict:
    try:
        cur = json.load(open(f))
        return cur if isinstance(cur, dict) else {}
    except (OSError, ValueError):
        return {}


def lives(cur: dict) -> bool:
    """The process of a lease is there (this host), or renewed it within LEASE_H hours (another host)."""
    import socket
    if cur.get("host") != socket.gethostname().split(".")[0]:
        return time.time() - float(cur.get("renewed") or 0) <= LEASE_H * 3600
    born = born_at(cur.get("pid"))
    return bool(born) and cur.get("start", born) == born


def is_pid(cur: dict, pid: int) -> bool:
    import socket
    return bool(pid) and cur.get("pid") == pid and cur.get("host") == socket.gethostname().split(".")[0] and lives(cur)


def renew(f: str, sid: str, pid: int) -> None:
    import socket
    t = f"{f}.tmp{os.getpid()}"
    with open(t, "w") as o:
        json.dump({"host": socket.gethostname().split(".")[0], "sid": sid, "pid": pid, "start": born_at(pid), "renewed": time.time()}, o)
    os.replace(t, f)


def track_file(r: str, name: str) -> str:
    return os.path.join(r, "process", f"track_{name}.json")


def held(r: str, pid: int, sid: str) -> set:
    """The tracks this session holds: those of its process (after /clear too), and those of the same conversation whose process is gone (the
    window was closed and opened again). Any other session takes a track only by `lab.py track take`. Read only: claim() makes it so."""
    out = set()
    for n in tracks(r) if pid else ():
        cur = lease(track_file(r, n))
        if is_pid(cur, pid):
            out.add(n)
        elif cur and sid and cur.get("sid") == sid and not lives(cur):
            out.add(n)
    return out


def stand(r: str) -> str:
    """The track whose session answers what is the lead's while no lead is there ("" = none): the oldest of those with a live session, once the lead's
    window is gone and its lease STAND_H old (qtopics 12-26: the lead was closed, two reviews and two checks reached nobody for nine hours). Read from
    the leases, written nowhere: a lead that opens again has everything back at once."""
    cur, ts = lease(os.path.join(r, "process", "owner.json")), tracks(r)
    if lives(cur) or time.time() - float(cur.get("renewed") or 0) < STAND_H * 3600:
        return ""
    try:                                                  # this hook is live in every project at once, its lab.py only from the next hourly sync
        if "def stands(" not in open(os.path.join(r, "scripts", "lab.py")).read():
            return ""
    except OSError:
        return ""
    return next((n for n in sorted(ts, key=lambda n: (ts[n].get("since") or 0, n)) if lives(lease(track_file(r, n)))), "")


def claim(r: str, pid: int, sid: str) -> set:
    """held(), with its leases renewed under the lock every taker uses."""
    import fcntl
    if not held(r, pid, sid):
        return set()
    with open(os.path.join(r, "process", "owner.lock"), "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        out = held(r, pid, sid)
        for n in out:
            renew(track_file(r, n), sid, pid)
        return out


def takes(f: str, cur: dict, sid: str) -> bool:
    """Whether a session whose process does not hold the lead's lease has it now (12-27 23:53: the lead's window was opened again, and in those seconds a
    window open beside it for a document became the lead for good). A living lead keeps it; the same conversation has it back at once (reopen(): when its window
    opens); any other once the lead was seen gone AWAY_S seconds ago. What the user wants otherwise: `lab.py track take lead`."""
    import socket
    if not cur:
        return True
    if lives(cur):
        return False
    if cur.get("sid") == sid or cur.get("host") != socket.gethostname().split(".")[0]:
        return True
    if not cur.get("gone"):
        with open(f + ".tmp", "w") as o:
            json.dump({**cur, "gone": time.time()}, o)
        os.replace(f + ".tmp", f)
        return False
    return time.time() - cur["gone"] >= AWAY_S


def reopen(r: str, sid: str, pid: int) -> None:
    """A window that opens with the lead's conversation is the lead from then on; its news still waits for the user's first message (watch())."""
    import fcntl
    f = os.path.join(r, "process", "owner.json")
    try:
        with open(os.path.join(r, "process", "owner.lock"), "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            cur = lease(f)
            if pid and sid and cur.get("sid") == sid and not lives(cur):
                renew(f, sid, pid)
    except OSError:
        pass


def owned(r: str, sid: str, pid: int, give) -> str:
    """One session owns a project's act lines (12-21: two actquant sessions answered the same review with D1 and D2). The lease
    <root>/process/owner.json {host, sid, pid, renewed} is read, taken and used under one lock. It stays with its Claude Code process
    while that lives (after /clear too); another session takes it, after its own first turn, only as takes() says (another host: not renewed
    for LEASE_H hours): a second window opened to ask something takes nothing (user 12-22).
    A session that holds a track never takes it; one of them stands in while there is no lead (stand()). Only the watcher of the owner or of a track gives lines (give(roles))."""
    import fcntl
    f = os.path.join(r, "process", "owner.json")
    try:
        with open(os.path.join(r, "process", "owner.lock"), "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            who, cur = held(r, pid, sid), lease(f)
            for n in who:
                renew(track_file(r, n), sid, pid)
            if is_pid(cur, pid) or not who and takes(f, cur, sid):
                renew(f, sid, pid)
                who.add("")
            elif stand(r) in who:
                who.add(STAND)
            return give(who) if who else ""
    except OSError:
        return ""


def watch(e: dict) -> int:
    """One watcher per session (an flock held for its life); it ends with its session (its parent gone) or after giving news. Only the
    project's owning session gives news (owned())."""
    import fcntl
    import socket
    r = here(e)
    if not r:
        return 0
    if e.get("hook_event_name") == "SessionStart" and not os.environ.get("KIT_WATCH_EVENT"):
        return 0                                        # settings from before 12-22; a watcher already running goes on
    sid = clean(e.get("session_id") or os.getppid())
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
    cc = cc_pid()
    shown = current(cc)
    if shown and shown.split()[0] != sid:
        return 0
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
        if current(cc) != shown:
            return 0                                    # /clear or /resume since: this session was left
        room()
        msg = owned(r, sid, cc, lambda who: news(r, key + ".told", who, e.get("transcript_path") or ""))
        if msg:
            print(whole(r, msg), file=sys.stderr)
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
        r = here(e)
        if r or os.path.isfile(os.path.join(cwd, "UPGRADING.md")):       # a project's session, or the template's own
            env(r)
        if r:
            if e.get("source") != "compact":            # a compaction is the same session going on: its watcher stays
                current(cc_pid(), clean(e.get("session_id")))
                reopen(r, clean(e.get("session_id")), cc_pid())
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart",
                                                     "watchPaths": [os.path.join(os.path.abspath(r), "process", "status.txt")]}}))
    elif ev == "FileChanged":
        f = e.get("file_path", "")
        if os.path.basename(f) == "status.txt" and e.get("event") != "unlink" and os.path.isfile(f):
            t = "\n".join([*quiet(os.path.dirname(os.path.dirname(f))), open(f, errors="replace").read().strip()]).strip()
            if t:
                print(json.dumps({"systemMessage": t[:4000]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
