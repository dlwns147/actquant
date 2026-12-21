#!/usr/bin/env python3
"""The PI's one background wait (no decisions: it only wakes the PI and says why). Run from the project root.

  python3 scripts/watch.py [--until HH:MM | --max SECONDS] [--ok TEXT ...] [--now]
  python3 scripts/watch.py --reconcile     append end lines for runs that ended (sacct / log stamps), then exit

Reads everything from the records, so nothing has to be typed in by hand:
  - calls in process/calls_running.txt (`pid@host name [output file]`, written by `track` / `ex` in scripts/kit.sh;
    a pid of another machine is never judged here, it wakes once as a site line);
  - runs still open in experiments/*/jobs.jsonl (last line per run_id; experiments with an outcome are skipped);
    SLURM ids from `job_id` or `where: slurm:<id>`; local pids from `pid`; ssh runs (`where: ssh:<host>`) from the
    START / EXIT stamps in their `end_file` on the server (sites.md "Ssh <host>:" gives the route, default `ssh <host>`);
  - optional process/site_status.<site>.sh, else process/site_status.sh (the project's own probe of remote servers and GPU lanes): every output line is a
    condition: "idle <lane>" = one of our GPU lanes has no work (or a job on it uses none), "end <run_id> ..." = a remote
    run finished but has no end line yet, "stall <what>" = something stuck; any other line wakes when it appears.

Wakes (prints `WAKE <time> <what>` lines and exits 0) when:
  - a call ends, or a run leaves the queue / its process is gone without an end line         -> handle it now
    (a run that ended cleanly while other runs of its experiment still run gets its end line written and does not
    wake: the wake comes on the last end, a failed or unknown end, and is listed as "recorded without waking");
  - an end line appears in jobs.jsonl during the wait (written by the job itself) with failed / unknown / killed, or
    the experiment's last open run gets one                                                    -> read the log / finalize;
  - an executor releases lanes (a `release` line in jobs.jsonl) while it still runs                -> fill them;
  - a call's streamed output (*.jsonl: `ex` stream-json, `cx --json` logs; a plain json receipt is written only at the
    end and is never judged) or a running job's log has not changed for stall_min / job_stall_min -> stalled;
  - runs of an experiment whose executor call is still alive are left to that executor (its stream shows if it is stuck);
  - a site line appears, or an "idle" lane stays idle for idle_min minutes;
  - the time limit is reached ("wait ended, no event": GPU checker, re-arm), listing what is still pending;
  - a process of the project older than 2 h that no record owns appears (a forgotten loop or driver).
Helpers started with `bg` (scripts/kit.sh, process/helpers.txt) are ended here when their experiment closes.
An end or stall that already holds when the wait starts wakes at once: handle it (write the run's end line, end a
stalled process) or pass --ok with a substring of
the condition once its reason is written in RESEARCH.md Now. Defaults: kit.json "watch": {"stall_min": 20,
"job_stall_min": 30, "idle_min": 10, "gather_s": 120, "calm_gather_s": 600} (events within gather_s of the first one wake
together; when every event so far is an ended call, up to calm_gather_s: failures, runs, stalls and lanes keep gather_s).
A wake prints, under its WAKE lines, the end of each ended call's answer, the experiment's decision lines, the log
end of a failed or stalled run, the lanes the probe reports now and RESEARCH.md Now, all at once and within
WAKE_BUDGET characters (the PI arms the wait with the Monitor tool, whose event carries ~3000 characters: 12-16); the
full text goes to process/last_wake.txt. A reported ended call's line moves from calls_running.txt to
process/calls_ended.txt. --now prints the current conditions and exits.
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

CFG = {"stall_min": 20, "job_stall_min": 30, "idle_min": 10, "gather_s": 120, "calm_gather_s": 600, "sibling_gather_s": 900,
       "defer_max_min": 60, "check_min": 60}
# A call tracked with class `defer` (`trackd` in scripts/kit.sh: an answer the PI's next step does not wait on) wakes
# nobody when it ends: it rides along with the next wake, unless its answer carries a stop marker or it has waited
# defer_max_min (issue 261217-2352: each PI wake costs far more than the Codex call it reports).
DEFER_MARK = re.compile(r"\b(STOP|KILL|INVALID|invalid|REJECT|conflict|violat\w*)\b")


def jsonl(p):
    out = []
    try:
        for ln in open(p, encoding="utf-8", errors="replace"):
            try:
                out.append(json.loads(ln))
            except ValueError:
                pass
    except OSError:
        pass
    return out


HOST = socket.gethostname().split(".")[0]


def sites():
    """scripts/sites.py (this machine's block of process/sites.md), loaded by path: `import site` is Python's own."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("kit_sites", Path(__file__).with_name("sites.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def alive(pid: str) -> bool:
    """A zombie (state Z: ended, not yet reaped by its parent, e.g. a detached spawn's child) counts as ended."""
    if not pid.isdigit():
        return False
    try:
        st = open(f"/proc/{pid}/stat").read()
    except OSError:
        return False
    return st[st.rfind(")") + 2:][:1] not in ("Z", "X")


def group_alive(pid: str) -> bool:
    """A local run is alive while its pid or any process of its process group / session lives (a wrapper that exits
    leaves its child running: 261211-0529)."""
    if alive(pid):
        return True
    if not pid.isdigit():
        return False
    for d in glob.glob("/proc/[0-9]*"):
        try:
            st = open(d + "/stat").read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if st[0] not in ("Z", "X") and pid in (st[2], st[3]):
            return True
    return False


def holder(path: str) -> str:
    """A live process of ours whose command line names this output path (issue 261213-0452), else ""."""
    base = os.path.abspath(path)
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == os.getpid():
            continue
        try:
            if os.stat(f"/proc/{d}").st_uid != os.getuid():
                continue
            cmd = open(f"/proc/{d}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if (base in cmd or path in cmd.split()) and "watch.py" not in cmd and not ended(d):   # a relative path: a whole word
            return d
    return ""


def ended(pid: str) -> bool:
    """Ended, checked twice 2 s apart, so a pid read mid-change is not reported as ended."""
    if alive(pid):
        return False
    time.sleep(2)
    return not alive(pid)


def lab_mode() -> bool:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import lab
    return lab.mode() == "lab"


def open_exps() -> set:
    """Experiments a live call names or a run not ended belongs to: never closed, even with an outcomes row (a later
    probe of the same experiment can run: 261211-0935)."""
    out = set()
    f = Path("process/calls_running.txt")
    for ln in (f.read_text().splitlines() if f.exists() else []):
        p = ln.split()
        if len(p) > 1 and ours(pidhost(p[0])[1]) and alive(pidhost(p[0])[0]):
            out |= set(re.findall(r"E-\d+", p[1]))
    for exp, _, x, _ in open_runs():
        pid = str(x.get("pid", ""))
        eta = parse_eta(x.get("eta"))          # a run expected about now belongs to live work whatever the outcomes row of
        if (pid.isdigit() and ours(x.get("host")) and not remote_host(x) and group_alive(pid)) \
                or (eta and time.time() - eta < 48 * 3600):          # an earlier probe says (261219-0039: no wake at its end)
            out.add(exp)
    return out


def closed_exps() -> set:
    return {o.get("exp") for o in jsonl("knowledge/outcomes.jsonl")} - open_exps()


def pidhost(tok: str):
    """'1234@gs14' -> ('1234', 'gs14'); a bare pid (older lines) belongs to this machine."""
    pid, _, host = str(tok).partition("@")
    return pid, host or HOST


def _host_of(where: str) -> str:
    """'ssh:gs11 container c1' / 'gs14:docker' / 'gs15' -> the host (first word before ':' or a space)."""
    w = str(where).strip()
    w = w[4:] if w.startswith("ssh:") else w
    return re.split(r"[:\s]", w, maxsplit=1)[0].strip() if w else ""


def remote_host(x: dict) -> str:
    """The server a run lives on when its `where` names one (`ssh:<host>[:..]` or a bare `<host>[:..]`), else ''
    (slurm, local, this machine). A remote run's pid is its launcher here (an ssh / docker start that exits at once):
    it closes only by its end_file's EXIT stamp, never by that pid (issue 261216-1442-qtopics-10ab)."""
    w = str(x.get("where", "")).strip()
    h = _host_of(w)
    if not h or h in ("slurm", "local") or w.startswith("slurm"):
        return ""
    return "" if h in (HOST, socket.gethostname()) else h


def ours(host) -> bool:
    """A pid is checked only on the machine it lives on: after a move, another site's pids are neither alive nor dead
    here (the move checklist ends or hands them over)."""
    return not host or str(host).split(".")[0] == HOST


def slurm_here(host) -> bool:
    """Was a Slurm job submitted on this machine? Its `host` is written by hand: a short form of this name counts
    ("login2" for "gsai-login-2": 261219-0039, four lanes read as another site's)."""
    short = lambda s: re.sub(r"[^a-z0-9]", "", str(s).split(".")[0].lower())
    return ours(host) or (len(short(host)) >= 4 and short(HOST).endswith(short(host)))


def is_wait(argv) -> bool:
    """A waiting watch.py: python running the script itself, not a shell or grep whose text names it (261219-0041)."""
    if not argv or not os.path.basename(argv[0]).startswith("python"):
        return False
    script = next((a for a in argv[1:] if not a.startswith("-")), "")
    return os.path.basename(script) == "watch.py" and not any(f in argv for f in ("--lanes", "--now", "--reconcile"))


def age_min(p: str):
    try:
        return (time.time() - os.path.getmtime(p)) / 60
    except OSError:
        return None


def squeue(ids):
    """{job_id: state} for the ids still queued; None when squeue cannot be asked."""
    if not ids:
        return {}
    try:
        r = subprocess.run(["squeue", "-h", "-j", ",".join(ids), "-o", "%i %T"], capture_output=True, text=True,
                           timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0 and "Invalid job id" not in r.stderr:
        return None
    return dict(ln.split()[:2] for ln in r.stdout.splitlines() if len(ln.split()) >= 2)


REAPED = []          # helpers ended by this watch (reported in the wake)
SKIP = ("watch.py", "issue.py", "slots.py", "sleep", "sshd", "ssh-agent", "tmux", "screen", "code-server", "node")


def procs():
    """{pid: (ppid, argv, cwd, age_s)} for this user's processes."""
    out, uid, now = {}, os.getuid(), time.time()
    tick = os.sysconf("SC_CLK_TCK")
    try:
        boot = float(open("/proc/uptime").read().split()[0])
    except OSError:
        return out
    for d in glob.glob("/proc/[0-9]*"):
        try:
            if os.stat(d).st_uid != uid:
                continue
            st = open(d + "/stat").read().rsplit(")", 1)[1].split()
            argv = open(d + "/cmdline", "rb").read().decode(errors="replace").split("\0")[:-1]
            out[int(d[6:])] = (int(st[1]), argv, os.readlink(d + "/cwd"), boot - int(st[19]) / tick)
        except (OSError, ValueError, IndexError):
            continue
    return out


def helpers(closed, c):
    """End helpers (process/helpers.txt, started by `bg`) of closed experiments; drop lines of dead ones."""
    f = Path("process/helpers.txt")
    if not f.exists():
        return set()
    keep, live = [], set()
    for ln in f.read_text().splitlines():
        p = ln.split()
        pid, host = pidhost(p[0]) if p else ("", "")
        if len(p) < 3 or not pid.isdigit():
            continue
        if not ours(host):
            keep.append(ln)                             # another site's helper: that site handles it
            continue
        if not alive(pid):
            continue
        if p[1] in closed:
            try:
                os.killpg(int(pid), 15)
            except OSError:
                pass
            REAPED.append(f"helper {p[1]}/{p[2]} (pid {pid}): its experiment is closed")
            continue
        keep.append(ln)
        live.add(int(pid))
    f.write_text("".join(x + "\n" for x in keep))
    return live


def strays(known, min_h=2):
    """Processes of this project older than min_h hours that no record owns (not a registered call, helper or run,
    nor their children): a forgotten loop or driver. Interactive shells and the kit's own tools are left out."""
    root, me = os.getcwd(), os.getpid()
    ps = procs()
    up, p = set(), me
    while p in ps and p not in up:
        up.add(p)
        p = ps[p][0]
    owned = set(known)
    grow = True
    while grow:
        grow = False
        for pid, (pp, _, _, _) in ps.items():
            if pp in owned and pid not in owned:
                owned.add(pid)
                grow = True
    out = {}
    for pid, (pp, argv, cwd, age) in ps.items():
        if pid in owned or pid in up or age < min_h * 3600 or len(argv) < 2:
            continue
        if pp in ps and ps[pp][1] == argv:          # a subshell of a reported script: report the script once
            continue
        if any(a.endswith("wake.py") for a in argv) and "loop" in argv:   # the kit's own container wake (issue 261217-2229)
            continue
        name = os.path.basename(argv[0])
        if argv[0].startswith("ssh") and ("[mux]" in " ".join(argv) or "-W" in argv):
            continue                                # a shared ssh connection (ControlMaster) or its jump hop
        if {name, os.path.basename(argv[1])} & set(SKIP) or name.startswith(("claude", "codex", "-")):
            continue
        if not (cwd == root or cwd.startswith(root + "/") or root + "/" in " ".join(argv)):
            continue
        out[pid] = f"{age / 3600:.0f} h: {' '.join(argv)[:120]}"
    return out


PART = re.compile(r"(?<![A-Za-z0-9])p\d+[a-z]?(?![A-Za-z0-9])")


def owned(rid: str, calls: list) -> bool:
    """Does a live executor own this run's end? `calls`: names of the live executor calls of the run's experiment. A call
    of another probe does not (261219-0208: exec_p52 was live, so three failed runs of p51c, whose executor had ended, woke
    nobody); a call or a run that names no probe cannot be told apart and counts as owned."""
    run = set(PART.findall(re.sub(r"E-\d+", " ", str(rid)).replace("_", " ")))
    for name in calls:
        own = set(PART.findall(re.sub(r"E-\d+", " ", name).replace("_", " ")))
        if not own or not run or own & run:
            return True
    return False


def snapshot(cfg) -> dict:
    """{condition: message}; condition keys start with end:, stall:, away: (a record of another machine, or Slurm unreachable here),
    ended: (an end line already in jobs.jsonl, e.g. written by the job: wakes only when it appears during the wait),
    site:, stray: or idle:."""
    c, busy = {}, {}             # busy: {experiment: names of its live executor calls} (a call owns its runs' ends)
    for ln in (open("process/calls_running.txt").read().splitlines() if os.path.exists("process/calls_running.txt") else []):
        p = ln.split()
        if len(p) > 1 and p[0].startswith("@") and ours(p[0][1:]):       # spawn leaves $! empty (261219-1529)
            c[f"stall:nopid {p[1]}"] = (f"call {p[1]} was registered without a pid, so its end wakes nobody: look at {p[2] if len(p) > 2 else 'its output'} "
                                        f"now and delete its line in process/calls_running.txt")
        if len(p) < 2 or not pidhost(p[0])[0].isdigit():
            continue
        (pid, host), name, out = pidhost(p[0]), p[1], (p[2] if len(p) > 2 else "")
        defer = len(p) > 3 and p[3] == "defer"
        if not ours(host):
            c[f"away:call {name}"] = (f"call {name} runs on {host}, not on this machine ({HOST}) -> check it there or, "
                                      f"if that site is left, follow PROCESS.md 'Moving to another site'")
            continue
        if ended(pid) and out and holder(out):   # a wrapper pid was tracked; the real call still holds its output path
            pid = holder(out)
        if ended(pid) and defer:
            a = age_min(out) if out else None
            mk = DEFER_MARK.search(answer_tail(out, n=40, width=4000) if out and os.path.exists(out) else "")
            why = (f"its answer says {mk.group(1)}" if mk else f"held {a:.0f} min" if a is not None
                   and a >= cfg.get("defer_max_min", 60) else "")
            if why:
                c[f"end:call {name}"] = f"call {name} (pid {pid}, deferred; wakes: {why}) ended; full answer: {out or '(no output file)'}"
            else:
                c[f"defer:call {name}"] = f"call {name} (pid {pid}, deferred) ended; full answer: {out or '(no output file)'}"
        elif ended(pid):
            bad = out and (os.path.exists(out + ".failed") or (os.path.isfile(out) and os.path.getsize(out) == 0))
            c[f"end:call {name}"] = (f"call {name} (pid {pid}) FAILED: empty answer {out}"
                                     + (f" ({open(out + '.failed', errors='replace').read().strip()[:200]})" if os.path.exists(out + ".failed") else "")
                                     if bad else f"call {name} (pid {pid}) ended; full answer: {out or '(no output file)'}")
        elif "exec" in name:
            for e in set(re.findall(r"E-\d+", name)):
                busy.setdefault(e, []).append(name)
        err = re.sub(r"\.jsonl?$", ".err", out) if out else ""
        if alive(pid) and err != out and os.path.exists(err):   # a call still held by the slot gate (slots.py wait)
            try:
                el = [ln for ln in open(err, errors="replace").read().splitlines() if "slot" in ln]
            except OSError:
                el = []
            a = age_min(err)
            if el and el[-1].startswith("waiting for a slot") and a is not None and a > 5:
                c[f"stall:slot {name}"] = (f"call {name} has waited {a:.0f} min for a slot ({el[-1][len('waiting for a slot: '):]}) "
                                           f"-> free memory / calls (close unused editor windows, end helpers) or start it elsewhere")
        if alive(pid) and out.endswith(".jsonl"):   # only streamed outputs grow while the call works
            a = age_min(out)
            if a is not None and a > cfg["stall_min"]:
                c[f"stall:call {name}"] = f"call {name} (pid {pid}) stalled: {out} unchanged for {a:.0f} min"
    closed = closed_exps()
    known = helpers(closed, c) | {int(pidhost(ln.split()[0])[0]) for ln in (open("process/calls_running.txt").read().splitlines()
                                  if os.path.exists("process/calls_running.txt") else [])
                                  if ln[:1].isdigit() and pidhost(ln.split()[0])[0].isdigit() and ours(pidhost(ln.split()[0])[1])}
    runs = []
    for f in sorted(glob.glob("experiments/*/jobs.jsonl")):
        exp = f.split("/")[1]
        if exp in closed:
            continue
        last = {}
        for x in jsonl(f):
            if x.get("run_id"):
                last[x["run_id"]] = {**last.get(x["run_id"], {}), **x}
        runs += [(exp, rid, x) for rid, x in last.items() if x.get("status") in (None, "running", "launched")
                 and not owned(rid, busy.get(exp, []))]
    sid = {}
    for exp, rid, x in runs:
        w = str(x.get("where", ""))
        j = str(x.get("job_id") or (w.split(":", 1)[1] if w.startswith("slurm:") else "")).strip()
        if j.isdigit() and not w.startswith(("ssh", "local")):     # a job_id of an ssh / local run is a pid, not Slurm
            if slurm_here(x.get("host")):
                sid[rid] = j
            else:
                c[f"away:job {rid}"] = (f"run {exp} {rid} (slurm {j}) was submitted from {x.get('host')}, not here -> "
                                        f"check it there (PROCESS.md 'Moving')")
    q = squeue(sorted(set(sid.values())))
    if sid and q is None:
        for rid, j in sid.items():
            c[f"away:slurm {rid}"] = (f"Slurm is not reachable from {HOST}: run {rid} (job {j}) -> check it where it "
                                      f"was submitted, or record the move (PROCESS.md 'Moving')")
    lag = {}
    far = remote_ends([(rid, x) for _, rid, x in runs], lag)
    live = {rid for _, rid, _ in runs} - set(far)
    def waiting(x):   # a run that declared `after` (run ids it waits on) is quiet while one of them still runs (issue 261217-2113)
        a = x.get("after") or []
        return any(r in live for r in ([a] if isinstance(a, str) else a))
    for exp, rid, x in runs:
        state = None
        if rid in far:
            c[f"end:job {rid}"] = (f"run {exp} {rid} on {x.get('where')} wrote EXIT {far[rid][0]} in "
                                   f"{x.get('end_file')} with no end line -> watch.py --reconcile")
        elif rid in sid and q is not None:
            state = q.get(sid[rid])
            if state is None:
                c[f"end:job {rid}"] = f"run {exp} {rid} (slurm {sid[rid]}) left the queue{job_state(sid[rid])} with no end line -> reconcile"
        elif x.get("pid") and not remote_host(x) and not ours(x.get("host")):
            c[f"away:job {rid}"] = f"run {exp} {rid} (pid {x['pid']}) runs on {x.get('host')}, not here -> check it there"
        elif x.get("pid") and not remote_host(x) and not group_alive(str(x["pid"])):
            c[f"end:job {rid}"] = f"run {exp} {rid} (pid {x['pid']}) is gone with no end line -> watch.py --reconcile"
        elif x.get("pid") and not remote_host(x):
            state = "RUNNING"
        if state == "RUNNING" and x.get("log"):
            a = age_min(x["log"])
            if a is not None and a > cfg["job_stall_min"] and not waiting(x):
                c[f"stall:job {rid}"] = f"run {exp} {rid} stalled: its log is unchanged for {a:.0f} min"
        elif rid not in far and remote_host(x) and lag.get(rid, 0) > cfg["job_stall_min"] and not waiting(x):
            c[f"stall:job {rid}"] = (f"run {exp} {rid} on {x.get('where')} stalled: its log is unchanged for "
                                     f"{lag[rid]:.0f} min (waiting on a gone pid or a GPU list fixed at launch?)")
    by_exp = {}
    for k in [k for k in c if k.startswith("stall:job ")]:
        by_exp.setdefault(next((e for e, r, _ in runs if r == k[10:]), "?"), []).append(k)
    for exp, ks in by_exp.items():          # several quiet runs of one experiment: one line (issue 261217-2113)
        if len(ks) > 2:
            for k in ks:
                del c[k]
            c[f"stall:job {exp}"] = (f"runs of {exp} stalled ({len(ks)}): {', '.join(k[10:] for k in ks)}: logs unchanged "
                                     f"for over {cfg['job_stall_min']} min (a run waiting on another names it in `after`)")
    for x in (x for _, _, x in runs):
        if str(x.get("pid", "")).isdigit() and ours(x.get("host")) and not remote_host(x):
            known.add(int(x["pid"]))
    for f in glob.glob("experiments/*/jobs.jsonl"):          # every run not ended owns its pid, whatever its status
        last = {}                                             # word or whether an executor still owns the experiment
        for x in jsonl(f):
            if x.get("run_id"):
                last[x["run_id"]] = {**last.get(x["run_id"], {}), **x}
        for x in last.values():
            if (x.get("event") != "end" and x.get("status") not in ("done", "failed", "unknown", "killed", "abandoned")
                    and str(x.get("pid", "")).isdigit() and ours(x.get("host"))):
                known.add(int(x["pid"]))
    first = FirstSeen()
    for f in sorted(glob.glob("experiments/*/jobs.jsonl")):  # ends the job wrote itself (no queue / pid event to see)
        exp = f.split("/")[1]
        last, rows = {}, {}
        for x in jsonl(f):
            if x.get("run_id"):
                last[x["run_id"]] = {**last.get(x["run_id"], {}), **x}
                rows[x["run_id"]] = rows.get(x["run_id"], 0) + 1
                tail = x["run_id"]
        t = os.path.getmtime(f)
        # the last run of a probe can fail after an earlier probe's outcomes row: its experiment then reads as closed
        # (there only a run with its own end time counts, for 2 h: an old record touched again reports nothing)
        span, t = (7200, 0) if exp in closed else (86400, t)
        recent = lambda x: time.time() - (parse_eta(x.get("end")) or t) < span
        for rid, x in last.items():
            if x.get("status") not in ("failed", "unknown", "killed"):
                continue
            # no end time: when a wait first saw the row, never the file's time, which every new run's line renews
            at = parse_eta(x.get("end")) or first.at(f"{exp} {rid} {rows[rid]}", os.path.getmtime(f) if rid == tail else 0)
            if time.time() - at < span and not owned(rid, busy.get(exp, [])):
                ENDED_AT[f"ended:job {rid}"] = at
                c[f"ended:job {rid}"] = f"run {exp} {rid} ended {x['status']} rc={x.get('rc')} -> read its log"
        if exp not in busy and exp not in closed and last \
                and not any(x.get("status") in (None, "running", "launched") for x in last.values()) \
                and any(recent(x) for x in last.values()):
            c[f"ended:exp {exp}"] = f"all runs of {exp} have end lines -> finalize / read the results"
    first.save()
    for f in sorted(glob.glob("experiments/*/jobs.jsonl")):  # lanes an executor released while it still runs
        if f.split("/")[1] in closed:
            continue
        for x in jsonl(f):
            if x.get("event") == "release" and x.get("lanes"):
                try:
                    old = time.time() - dt.datetime.fromisoformat(str(x.get("at"))).timestamp() > 6 * 3600
                except ValueError:
                    old = False
                if not old:
                    c[f"released:{f.split('/')[1]} {x.get('call', '')} {x['lanes']}"] = (
                        f"lanes {x['lanes']} released by {f.split('/')[1]} {x.get('call', '')} -> fill from the ready "
                        f"buffer (PROCESS.md 'GPU lanes')")
    for pid, m in strays(known).items():
        c[f"stray:{pid}"] = f"unregistered process {pid} ({m}) -> start helpers with `bg` (kit.sh) or end it"
    probe = probe_path()
    if probe:
        try:
            r = subprocess.run(["bash", probe], capture_output=True, text=True, timeout=120)
            for ln in r.stdout.splitlines():
                ln = ln.strip()
                if ln and not ln.startswith("busy"):         # `busy <lane>`: checked, nothing to do (261218-0028)
                    kind = ln.split()[0] if ln.split()[0] in ("idle", "end", "stall") else "site"
                    if kind == "end" and any(owned(ln.split()[1] if len(ln.split()) > 1 else "", busy[e])
                                             for e in set(re.findall(r"E-\d+", ln)) & set(busy)):
                        continue
                    # an `end <id>` line is keyed by its id: its age or wording changes between probes, and a new key woke every
                    # poll (261220-1632-actquant-0118: ~100 old remote step ends re-reported on every wake)
                    c[f"{kind}:{' '.join(ln.split()[:2])}" if kind == "end" else f"{kind}:{ln}"] = ln
        except (OSError, subprocess.TimeoutExpired):
            pass
    return c


def probe_path() -> str:
    try:
        return sites().probe()
    except Exception:                                  # noqa: BLE001 — an old project without sites.py
        return "process/site_status.sh" if os.path.exists("process/site_status.sh") else ""


def probe_exits() -> dict:
    """{run_id: (rc, end_epoch, None)} from the site probe's `end <run_id> ... EXIT <rc> ... <epoch>` lines: the stamp
    the probe read where this process cannot (issue 261216-2236-subset-05aa: a wake reported EXIT 0 from the probe,
    --reconcile wrote nothing and the PI appended the end lines by hand)."""
    probe, out = probe_path(), {}
    if not probe:
        return out
    try:
        r = subprocess.run(["bash", probe], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return out
    for ln in r.stdout.splitlines():
        m = re.match(r"\s*end (\S+)\b.*?\bEXIT (-?\d+)\D+?(\d{9,11})\b", ln)
        if m:
            out[m.group(1)] = (int(m.group(2)), int(m.group(3)), None)
    return out


def open_runs(closed=()):
    """[(exp, run_id, merged record, jobs file)] for runs whose last state is running / launched."""
    out = []
    for f in sorted(glob.glob("experiments/*/jobs.jsonl")):
        exp = f.split("/")[1]
        if exp in closed:
            continue
        last = {}
        for x in jsonl(f):
            if x.get("run_id"):
                last[x["run_id"]] = {**last.get(x["run_id"], {}), **x}
        out += [(exp, rid, x, f) for rid, x in last.items() if x.get("status") in (None, "running", "launched")]
    return out


def job_state(j) -> str:
    """' (FAILED, exit 1)' while Slurm still remembers the job (scontrol, about 5 min), else ''."""
    s = scontrol(j)
    return f" ({s[0]}, exit {s[1]})" if s else ""


def scontrol(j):
    """(state, rc, elapsed_s, end_epoch) of a job that just ended, or None: sacct can be closed to users."""
    try:
        t = subprocess.run(["scontrol", "show", "job", str(j)], capture_output=True, text=True, timeout=30).stdout
        f = dict(re.findall(r"(JobState|ExitCode|StartTime|EndTime)=(\S+)", t))
        ts = {k: dt.datetime.fromisoformat(f[k]).timestamp() if f.get(k, "")[:1].isdigit() else None
              for k in ("StartTime", "EndTime")}
        el = int(ts["EndTime"] - ts["StartTime"]) if ts["StartTime"] and ts["EndTime"] else 0
        return f["JobState"], int(f["ExitCode"].split(":")[0]), el, ts["EndTime"]
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError):
        return None


def sacct(j):
    try:
        r = subprocess.run(["sacct", "-j", j, "-X", "-n", "-P", "-o", "State,ExitCode,ElapsedRaw,End"],
                           capture_output=True, text=True, timeout=60)
        st, ec, el, end = r.stdout.splitlines()[0].split("|")[:4]
        end_ts = dt.datetime.fromisoformat(end).timestamp() if end[:1].isdigit() else None
        return st.split()[0], int(ec.split(":")[0]), int(el or 0), end_ts
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None


def log_end(log):
    """(rc, end_epoch, start_epoch) from the documented log stamps, or None."""
    try:
        t = open(log, encoding="utf-8", errors="replace").read()
    except OSError:
        return None
    t = _from_last_start(t)
    e = re.findall(r"^EXIT (-?\d+) (\d+)", t, re.M) or [(c, ep) for ep, c in re.findall(r"RLOOP_END_EPOCH (\d+) rc=(-?\d+)", t)]
    if not e:
        return None
    st = re.findall(r"^(?:START|RLOOP_START_EPOCH) (\d+)", t, re.M)
    return int(e[-1][0]), int(e[-1][1]), int(st[0]) if st else None


def _from_last_start(t: str) -> str:
    """The text from the last START stamp on: a log or end_file that a later job reuses (a chain after a data job, a
    copy of an earlier log) carries the earlier job's EXIT before the new START, and that EXIT never ends the new run
    (issue 261217-0509-subset-a107)."""
    m = list(re.finditer(r"^(?:START|RLOOP_START_EPOCH) \d+", t, re.M))
    return t[m[-1].start():] if m else t


def stamps(t, launched=None):
    """(rc, end_epoch, start_epoch) from START / EXIT stamps in text t, the last EXIT after the last START and not
    older than the launch."""
    t = _from_last_start(t)
    try:
        t0 = dt.datetime.fromisoformat(str(launched)).timestamp() - 120 if launched else 0
    except ValueError:
        t0 = 0
    e = [(int(c), int(ep)) for c, ep in re.findall(r"^EXIT (-?\d+) (\d+)", t, re.M) if int(ep) >= t0]
    if not e:
        return None
    st = [int(x) for x in re.findall(r"^START (\d+)", t, re.M) if t0 <= int(x) <= e[-1][1]]
    return e[-1][0], e[-1][1], st[-1] if st else None


def remote_ends(runs, ages=None):
    """{run_id: (rc, end, start)} for runs (on a server: `where: [ssh:]<host>`) whose `end_file` (absolute path on the server of
    the file that gets the job's START / EXIT stamps) holds an EXIT written after the launch. Read here when the path
    exists on this machine, else with one ssh call per host: this site's "Ssh <host>:" field in process/sites.md
    (the command that reaches it), default `ssh <host>`. Unreachable or no stamp -> nothing (decides nothing).
    With `ages` (a dict) the same read fills {run_id: minutes since its log (else end_file) last changed}, so a remote
    run is checked for a stall like a local one (issue 261217-0454-qtopics-00b5)."""
    by, out = {}, {}
    for rid, x in runs:
        w, f = str(x.get("where", "")), str(x.get("end_file", "")).strip()
        if f.startswith("/"):                          # where: "ssh:<host>[:..]", "<host>[:..]", slurm / local (read here)
            h = _host_of(w)
            by.setdefault("" if h in ("slurm", "local") else h, []).append((rid, x, f))
    for host, items in by.items():
        texts, lage = {}, {}
        lg = {f: (str(x.get("log", "")).strip() if str(x.get("log", "")).startswith("/") else f) for _, x, f in items}
        for _, _, f in items:
            if os.path.exists(f):
                try:
                    texts[f] = open(f, encoding="utf-8", errors="replace").read()
                    lage[f] = age_min(lg[f])
                except OSError:
                    pass
        far = sorted({f for _, _, f in items if f not in texts})
        if far and host:
            argv = _ssh_argv(host)
            script = "; ".join(f"echo '=== {i}'; grep -a -E '^(START|EXIT) ' {shlex.quote(f)} 2>/dev/null; "
                               f"m=$(stat -c %Y {shlex.quote(lg[f])} 2>/dev/null) && echo \"@AGE $(( $(date +%s) - m ))\""
                               for i, f in enumerate(far))
            try:
                r = subprocess.run(argv + [script], capture_output=True, text=True, timeout=60)
                cur = None
                for ln in r.stdout.splitlines():
                    if re.fullmatch(r"=== \d+", ln) and int(ln[4:]) < len(far):
                        cur = far[int(ln[4:])]
                        texts[cur] = ""
                    elif cur and re.fullmatch(r"@AGE -?\d+", ln):
                        lage[cur] = int(ln[5:]) / 60
                    elif cur:
                        texts[cur] += ln + "\n"
            except (OSError, subprocess.TimeoutExpired):
                pass
        for rid, x, f in items:
            if ages is not None and lage.get(f) is not None:
                ages[rid] = lage[f]
            le = stamps(texts.get(f, ""), x.get("launched"))
            if le:
                out[rid] = le
    return out


def reconcile():
    """Append end lines for runs that have ended (Slurm job left the queue, local pid gone, or the log carries its EXIT
    stamp, or an ssh run's `end_file` on its server does), from sacct or the log stamps; nothing found -> "unknown".
    Never edits a line. Prints what it wrote and what still runs."""
    import fcntl
    lk = open("process/reconcile.lock", "a") if os.path.isdir("process") else None
    if lk:
        fcntl.flock(lk, fcntl.LOCK_EX)                 # one writer at a time (a run's exit and the hourly check): no duplicate ends
    wrote, still = [], []
    runs = open_runs()      # every experiment: one with an outcomes row (a probe result) still has runs to close (261217-1040)
    ids = {}
    for exp, rid, x, f in runs:
        w = str(x.get("where", ""))
        j = str(x.get("job_id") or (w.split(":", 1)[1] if w.startswith("slurm:") else "")).strip()
        if j.isdigit() and not w.startswith(("ssh", "local")) and slurm_here(x.get("host")):
            ids[rid] = j
    q = squeue(sorted(set(ids.values())))
    far = remote_ends([(rid, x) for _, rid, x, _ in runs])
    les = {rid: far.get(rid) or (log_end(x["log"]) if x.get("log") else None) for _, rid, x, _ in runs}
    via_probe = set()
    if any(not les[rid] and remote_host(x) for _, rid, x, _ in runs):
        pe = probe_exits()
        via_probe = {rid for rid, v in les.items() if not v and rid in pe}
        les = {rid: v or pe.get(rid) for rid, v in les.items()}
    for exp, rid, x, f in runs:
        w = str(x.get("where", ""))
        le = les[rid]
        if rid not in ids and not ours(x.get("host")) and not le:       # another machine's run: only its own EXIT stamp closes it here
            still.append(f"{exp} {rid} (on {x.get('host')}: check it there)")
            continue
        if rid in ids:
            gone = q is not None and ids[rid] not in q
        elif str(x.get("pid", "")).isdigit() and not remote_host(x):
            gone = ours(x.get("host")) and not group_alive(str(x["pid"]))
            a = age_min(x["log"]) if gone and x.get("log") else None
            if a is not None and a < 10:              # its log still grows: something of the run lives on
                gone = False
        else:
            gone = False
        if not gone and (not le or rid in ids):       # a Slurm job still queued or running: a submit wrapper's EXIT is not its end
            still.append(f"{exp} {rid}")
            continue
        line = {"run_id": rid, "exp": exp, "event": "end", "by": "PI check (watch.py --reconcile)"}
        src = "sacct"
        sa = sacct(ids[rid]) if rid in ids else None
        if not sa and not le and rid in ids:
            sa, src = scontrol(ids[rid]), "scontrol"
        if sa and sa[0] not in ("PENDING", "RUNNING"):
            line.update(status="done" if sa[0] == "COMPLETED" and sa[1] == 0 else "failed", rc=sa[1], slurm_state=sa[0],
                        **({"end": int(sa[3])} if sa[3] else {}), **({"start": int(sa[3]) - sa[2]} if sa[3] and sa[2] else {}),
                        **{"from": src})
        elif le:
            line.update(status="done" if le[0] == 0 else "failed", rc=le[0], end=le[1],
                        **{"from": "site probe EXIT line" if rid in via_probe else "log"})
            if le[2]:
                line["start"] = le[2]
        else:
            line.update(status="unknown", **{"from": "nothing: no sacct record, no EXIT stamp in the log"})
        g = str(x.get("gpus", ""))
        if rid in ids and not sa and line.get("from") == "log" and line.get("end", 0) - line.get("start", 0) < 120:
            # a wrapper that ended within two minutes only submitted: its times are the submission's, not the job's
            line.pop("start", None)
            line.update(status="unknown", hours_note="no Slurm accounting; the log is the submit wrapper's, not the job's")
        if g.isdigit() and line.get("start") and line.get("end"):
            line["gpu_h"] = round(int(g) * (line["end"] - line["start"]) / 3600, 4)
        with open(f, "a") as fh:
            fh.write(json.dumps(line) + "\n")
        wrote.append(f"{exp} {rid} -> {line['status']} rc={line.get('rc')} ({line['from']})")
        if lab_mode() and line.get("status") != "unknown":    # lab: said at once to the owning session (hooks/status-hook.py)
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import lab
            lab.news(lab.ended_text(line))
    print("wrote:\n" + ("\n".join(f"- {w}" for w in wrote) or "- none"))
    print(f"still open ({len(still)}):\n" + "\n".join(f"- {s}" for s in still))
    return 0


def github_main() -> str:
    """The template's main sha on GitHub (issue.py's remote and ssh key), '' when unreachable."""
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("kit_issue", Path(__file__).with_name("issue.py"))
        iss = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(iss)
        iss.setup(Path.cwd())
        env = dict(os.environ)
        sc = iss._ssh_command()
        if sc:
            env["GIT_SSH_COMMAND"] = sc
        r = subprocess.run(["git", "ls-remote", iss.cfg()["remote"], "refs/heads/main"], capture_output=True,
                           text=True, env=env, timeout=30)
        return r.stdout.split()[0] if r.returncode == 0 and r.stdout.strip() else ""
    except Exception:                                  # noqa: BLE001
        return ""


def resume_tidy() -> list:
    """The `TIDY:` lines of this project's Resume (hooks/session-start.sh, the kit's copy next to this script): the
    parts a session start cannot show whole. The Resume is the one place their limits live."""
    hook = Path(__file__).resolve().parent.parent / "hooks" / "session-start.sh"
    if not hook.exists() or not (Path("RESEARCH.md").exists() or Path("process").is_dir()):
        return []
    try:
        out = subprocess.run(["bash", str(hook), "."], capture_output=True, text=True, timeout=60,
                             env={**os.environ, "KIT_NO_MAINT": "1"}).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [ln for ln in out.splitlines() if ln.startswith("TIDY:")]


def kit_behind() -> str:
    """One line when GitHub's template main is past CLAUDE.md's `Kit:` line, else '' (user 12-13: GitHub is the
    reference, not a local clone, which can be another project's copy). The count comes from the template clone when
    it has both commits."""
    try:
        m = re.search(r"Kit:\s*`?([0-9a-f]{7,40})", open("CLAUDE.md").read())
        if not m:
            return ""
        try:                                           # kit_sync.py (from hourly.py) keeps it current by itself; say it only when that stopped
            if time.time() - json.loads(Path("process/kit_sync.json").read_text())["t"] < 26 * 3600:
                return ""
        except (OSError, ValueError, KeyError, TypeError):
            pass
        kit, head = m.group(1), github_main()
        if not head or head.startswith(kit):
            return ""
        s = sites()
        clone = next((c for c in (s.get("template clone"), s.template_found())
                      if c and os.path.isdir(os.path.join(c, ".git")) and not os.path.exists(os.path.join(c, "CHARTER.md"))), "")
        n = "?"
        if clone:
            r = subprocess.run(["git", "-C", clone, "rev-list", "--count", f"{kit}..{head}"],
                               capture_output=True, text=True, timeout=20)
            n = r.stdout.strip() if r.returncode == 0 else "?"
    except Exception:                                  # noqa: BLE001
        return ""
    if n == "0":
        return ""
    return (f"KIT BEHIND: GitHub main {head[:7]} is {n} commit(s) after {kit} -> `python3 "
            "scripts/kit_sync.py`, then what it lists")


def _detached(pid: int) -> bool:
    try:
        return os.readlink(f"/proc/{pid}/fd/1") == "/dev/null"
    except OSError:
        return False


def unarmed() -> str:
    """One line when no waiting watch.py runs in this root: an ended call or run then waits for the next scheduled
    prompt (12-13: a project's PI ran only from an hourly cron prompt; each 2-30 min step waited up to an hour)."""
    root = os.getcwd()
    for pid, (_, argv, cwd, _) in procs().items():
        if pid == os.getpid() or cwd != root:
            continue
        if is_wait(argv) and not _detached(pid):
            return ""
    return ("UNARMED: no watch.py waits in this project (a `nohup ... >/dev/null &` watch wakes nobody), so an ended "
            "call or run waits for a wake.py recovery -> start `python3 scripts/watch.py` "
            "with the Monitor tool (timeout_ms 1800000) now, first act of this check")


def checkers(lane_lines: list) -> str:
    """One CHECKERS line for the status summary (user 12-15): is each watcher of this project working? The wait
    (watch.py armed, until when), the GPU checker (this probe), the cron wake (crontab line, this root registered),
    the `bg` helpers (alive / dead). No decision: a part that is not ok says what restores it."""
    root = os.getcwd()
    until = ""
    for pid, (_, argv, cwd, _) in procs().items():
        if pid != os.getpid() and cwd == root and is_wait(argv) and not _detached(pid):
            until = argv[argv.index("--until") + 1] if "--until" in argv[:-1] else "armed"
    parts = [f"wait armed until {until}" if until and until != "armed" else ("wait armed" if until else
                                                                              "wait UNARMED (arm it now)")]
    idle = sum(1 for ln in lane_lines if ln.startswith("idle"))
    parts.append(f"GPU checker ok ({len(lane_lines)} lines, {idle} idle)")
    try:
        cron = subprocess.run(["crontab", "-l"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        cron = ""
    reg = Path(os.environ.get("KIT_WAKE_DIR") or Path.home() / ".cache/rloop/wake") / "roots.txt"
    real = os.path.realpath(root)
    registered = reg.exists() and any(os.path.realpath(ln.split("\t")[0]) == real
                                      for ln in reg.read_text(errors="ignore").splitlines() if ln.strip())
    wd = Path(os.environ.get("KIT_WAKE_DIR") or Path.home() / ".cache/rloop/wake")
    try:                                               # a container's wake.py loop stands in for cron (issue 261217-2229)
        lp, ps = int((wd / "loop.lock").read_text().split()[0]), procs()
        loop = lp in ps and any(a.endswith("wake.py") for a in ps[lp][1])
    except (OSError, ValueError, IndexError):
        loop = False
    if "wake.py" not in cron and not loop:
        parts.append("cron wake MISSING (a new session starts it: hooks/session-start.sh; by hand: template clone "
                     "python3 scripts/install_hook.py --machine <root>)")
    elif not registered:
        parts.append("cron wake on, this root NOT registered (the session-start hook registers it: a session folder above several "
                     "roots needs a .kit-root file naming this root, then a session restart)")
    else:
        parts.append("cron wake ok" + (" (loop)" if loop and "wake.py" not in cron else ""))
    hf = Path("process/helpers.txt")
    if hf.exists():
        hs = [ln.split() for ln in hf.read_text(errors="ignore").splitlines() if ln.split()]
        mine = [h for h in hs if ours(pidhost(h[0])[1])]
        dead = [f"{h[1]}/{h[2]}" for h in mine if len(h) > 2 and not alive(pidhost(h[0])[0])]
        parts.append(f"helpers {len(mine) - len(dead)} alive" + (f", DEAD: {', '.join(dead[:4])}" if dead else ""))
    return "CHECKERS: " + "; ".join(parts)


def _gate_rows(f: str) -> list:
    m = re.findall(r"```gate\s*\n(.*?)```", open(f, errors="ignore").read(), re.S)
    if not m:
        return []
    try:
        import yaml
        g = yaml.safe_load(m[-1])
    except Exception:                                  # noqa: BLE001
        return []
    rows = g.get("gate", []) if isinstance(g, dict) else g
    return [r for r in rows or [] if isinstance(r, dict)]


FOLLOWUPS_SINCE = 1797168654   # 2026-12-13 22:30 KST, when this check came: batches started before it are not re-opened
#                                (12-14: it set off 28 re-gates of closed batches within 21 min)


def followups(days: float = 3, grace_h: float = 2) -> list:
    """Gate outcomes nobody acted on (12-13 audit: of 17 valuable candidates not adopted, 8 died on a fix or a cheap
    measurement already named): no dispositions, a repair never re-gated, an accept_if not applied, a PARK whose
    measurement has no trace. Mechanical: file times and the words in dispositions.md."""
    out, now = [], time.time()
    for b in sorted(glob.glob("scouts/*/")):
        gates = glob.glob(b + "*gate*.md")
        born = b + "candidates.md"
        if not gates:
            continue
        t0 = os.path.getmtime(born if os.path.exists(born) else min(gates, key=os.path.getmtime))
        m = re.match(r"(\d{6})-(\d{4})", b.rstrip("/").split("/")[-1])
        if m:                                          # the batch's name is its start
            try:
                t0 = min(t0, time.mktime(time.strptime(m.group(1) + m.group(2), "%y%m%d%H%M")))
            except ValueError:
                pass
        if now - t0 > days * 86400 or t0 < FOLLOWUPS_SINCE:
            continue
        last_gate = max(os.path.getmtime(f) for f in gates)
        if now - last_gate < grace_h * 3600:
            continue
        dp = b + "dispositions.md"
        dis = open(dp, errors="ignore").read() if os.path.exists(dp) else ""
        name = b.rstrip("/").split("/")[-1]
        if not dis.strip():
            out.append(f"FOLLOW-UP {name}: no dispositions.md")
            continue
        reps = [f for f in glob.glob(b + "repair_*.md") + glob.glob(b + "pk_*/repair_*.md")]
        if reps and max(map(os.path.getmtime, reps)) > last_gate \
                and not re.search(r"(?i)dropped|withdrawn|withdrew|re-gate not run:", dis):   # 261217-2230
            out.append(f"FOLLOW-UP {name}: a repair is newer than every gate -> re-gate it (last repair included)")
        last = {}
        for f in sorted(gates, key=os.path.getmtime):
            for r in _gate_rows(f):
                last[(str(r.get("id")), "codex" in f)] = r
        for k in sorted({k for k, _ in last}):
            rs = [last[(k, c)] for c in (True, False) if (k, c) in last]
            if any(str(r.get("accept_if") or "").strip() for r in rs) and "accept_if" not in dis:
                out.append(f"FOLLOW-UP {name} {k}: accept_if written, not applied in dispositions.md")
            vs = [str(r.get("verdict", "")).upper() for r in rs]
            if len(rs) == 2 and "PARK" in vs and "REJECT" not in vs \
                    and all(str(r.get("class", "")).lower() in ("strong", "moderate") for r in rs) \
                    and not re.search(re.escape(k) + r"[^\n]*(E-\d+|probe|feasib|measur|retired|settled|queued)", dis, re.I):
                out.append(f"FOLLOW-UP {name} {k}: both gates value it, PARK, no measurement recorded -> assign its check")
    return sorted(set(out))


def parse_eta(v):
    """An eta as epoch seconds: an epoch number or a local ISO time ("2026-12-14T21:30"); None when unreadable."""
    if v in (None, ""):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        pass
    try:
        return dt.datetime.fromisoformat(str(v).strip().replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def results(now=None) -> list:
    """One line per open experiment with a run not ended: when its result is expected (the latest `eta` of its open
    runs, or an experiment-level `{"event": "eta", "exp": ...}` line in its jobs.jsonl, the last one counting), and
    OVERDUE / eta missing (user 12-14: every experiment says when its result comes)."""
    now = now or time.time()
    closed = closed_exps()
    by = {}
    for exp, rid, x, f in open_runs(closed):
        by.setdefault(exp, {"runs": [], "f": f})["runs"].append((rid, parse_eta(x.get("eta"))))
    out = []
    for exp in sorted(by):
        exp_eta = None
        for x in jsonl(by[exp]["f"]):
            if x.get("event") == "eta" and not x.get("run_id"):
                exp_eta = parse_eta(x.get("eta"))
        runs = by[exp]["runs"]
        miss = [r for r, e in runs if e is None]
        etas = [e for _, e in runs if e is not None] + ([exp_eta] if exp_eta else [])
        if miss and not exp_eta:
            out.append(f"RESULT {exp}: {len(runs)} run(s) open, no eta for {', '.join(miss[:3])}"
                       f"{' ...' if len(miss) > 3 else ''} -> append {{\"run_id\": ..., \"event\": \"eta\", \"eta\": "
                       "\"YYYY-MM-DDTHH:MM\"} (when its result is expected) to its jobs.jsonl")
            continue
        last = max(etas)
        when = dt.datetime.fromtimestamp(last).strftime("%m-%d %H:%M")
        if now > last:
            out.append(f"RESULT {exp}: OVERDUE {(now - last) / 3600:.1f} h (eta {when}, {len(runs)} run(s) open) -> "
                       "read the runs' last log lines; record the end or a new eta line with the reason")
        else:
            out.append(f"RESULT {exp}: eta {when} (in {(last - now) / 3600:.1f} h, {len(runs)} run(s) open)")
    return out


def strategy_due() -> str:
    """A reminder when Now's Goal status counts three or more candidates closed since the last strategy review
    (PROCESS.md "Goal strategy review"; 12-18: one project had nine before it opened one)."""
    try:
        now = Path("RESEARCH.md").read_text(errors="replace").split("## Now", 1)[1].split("\n## ", 1)[0]
    except (OSError, IndexError):
        return ""
    ns = [int(n) for n in re.findall(r"closed (?:without[^:\n]*)?since (?:the |its )?last strategy review[^:\n]*:\s*(\d+)", now, re.I)]
    if ns and max(ns) >= 3:
        return (f"STRATEGY REVIEW due: {max(ns)} candidates closed since the last strategy review (Goal status): make a "
                "new plan for the goal in this turn (PROCESS.md \"Joint plan\")")
    return ""


def unassessed() -> list:
    """Valid derivations whose models were never scored for prediction (PROCESS.md "Predictive assessment"; 12-18: no
    derivation in three projects had one; a model checked only when the user asked). Rows of one id are merged; an
    `assessment` field (an outcome, or "none — not predictive: ...") clears it; invalid / known / closed rows do not count."""
    f = Path("knowledge/derivations.jsonl")
    if not f.exists():
        return []
    rows = {}
    for ln in f.read_text(errors="replace").splitlines():
        try:
            x = json.loads(ln)
        except ValueError:
            continue
        if isinstance(x, dict) and x.get("id"):
            rows.setdefault(x["id"], {}).update(x)
    out = []
    for i, x in rows.items():
        s = " ".join(str(x.get(k, "")) for k in ("verdict", "status", "review")).lower()
        if "valid" not in s.replace("invalid", "") or re.search(r"\b(known|closed|negative|stopped|dropped)\b", s):
            continue
        if not x.get("assessment"):
            out.append(i)
    return out


NOVELTY_SINCE = float(os.environ.get("KIT_NOVELTY_SINCE", 1797723000))     # 2026-12-20 08:30 KST: readings after it


def novelty_due() -> list:
    """(reading, arm) of each gain a reading names (`gains:`) that no novelty check (process/novelty/*/arm.md) nor an idea cycle's advance covers."""
    out, done = [], " ".join(f.read_text(errors="replace") for f in Path("process/novelty").glob("*/arm.md")) if Path("process/novelty").is_dir() else ""
    for r in sorted(Path("process/readings").glob("*/reading.md")) if Path("process/readings").is_dir() else []:
        if r.stat().st_mtime < NOVELTY_SINCE:
            continue
        m = re.search(r"^\s*gains:\s*[\"']?(.*?)[\"']?\s*$", r.read_text(errors="replace"), re.M)
        if not m or re.match(r"\W*none\b", m.group(1), re.I):
            continue
        for g in [x.strip() for x in m.group(1).split(";") if " over " in x]:
            arm = g.split(" over ")[0].strip(" -`*")
            w = re.search(r"process/ideas/([\w.-]+)", arm)
            if f"Arm: {arm}\nReading: {r}" in done or f"Reading: {r}" in done and arm in done or (w and Path(f"process/ideas/{w.group(1)}/advance.md").is_file()):
                continue
            out.append((str(r), arm))
    return out


def lanes() -> int:
    """The GPU checker: one run of this machine's probe; idle lanes first. Exit 1 when the project has no probe."""
    try:
        probe = sites().probe()
    except Exception:                                  # noqa: BLE001
        probe = "process/site_status.sh" if os.path.exists("process/site_status.sh") else ""
    try:                                               # 12-15: calls held by the user memory cap stalled every project
        import importlib.util
        spec = importlib.util.spec_from_file_location("kit_slots", Path(__file__).with_name("slots.py"))
        sl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sl)
        why, _ = sl.check(os.getcwd())
        if any("this user" in w for w in why):
            print(f"BLOCKED: new model calls wait for memory ({'; '.join(why)}) -> tell the user: close unused editor "
                  "windows on this machine (the kit cannot free them)")
    except Exception:                                  # noqa: BLE001
        pass
    if not probe:
        print("NO GPU PROBE: our lanes are unchecked -> write process/site_status.sh (templates/site_status.example.sh)")
        return 1
    try:
        out = subprocess.run(["bash", probe], capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"GPU PROBE FAILED ({probe}): {e}")
        return 1
    ls = [ln.strip() for ln in out.splitlines() if ln.strip()]
    kb = kit_behind()
    if kb:
        print(kb)
    for t in resume_tidy():                            # parts the Resume cannot show whole (user 12-18: no file caps)
        print(t)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import lab as _lab
    lab = _lab.mode() == "lab"                         # lab mode: the researcher's own judgment, none of the PI process's due lines
    sd = None if lab else strategy_due()
    if sd:
        print(sd)
    try:                                               # a plan waiting for its answer, or whose branches do not fit
        if lab:
            raise StopIteration
        import contextlib, io, plan
        with contextlib.redirect_stdout(io.StringIO()) as o:
            plan.show(None)
        for x in o.getvalue().splitlines():
            if "WAITING" in x or "PLAN DUE" in x or x.startswith(("THEORY STOP", "ASK THE USER")):
                print(x)
    except StopIteration:
        pass
    except (Exception, SystemExit) as e:
        print(f"plans not read: {e}")
    for r, arm in ([] if lab else novelty_due()):
        print(f"NOVELTY DUE: {r} {arm}: a gain over the existing methods -> novelty {r} \"{arm}\" before anything calls it new (PROCESS.md 'Result reading')")
    ua_ = [] if lab else unassessed()
    if ua_:
        print(f"UNASSESSED: {', '.join(ua_)}: valid models never scored for prediction -> a predictive assessment each "
              "(frozen, vs a simple strong rival, retrodiction on data in hand first) or `assessment: \"none — not "
              "predictive: <why>\"` (PROCESS.md \"Predictive assessment\")")
    fd = Path("process/findings.md")                  # findings digest every 4 h (PROCESS.md Regular check; user 12-15)
    if not lab and Path("CHARTER.md").exists() and (not fd.exists() or time.time() - fd.stat().st_mtime > 4 * 3600):
        age = f"last {(time.time() - fd.stat().st_mtime) / 3600:.1f} h ago" if fd.exists() else "none yet"
        print(f"FINDINGS DIGEST due ({age}): write it now for a reader outside the project: plain words, no bare ids or codes (PROCESS.md \"Regular check\")")
    idle = [ln for ln in ls if ln.startswith("idle")]
    if not ls:                                        # 261213-1940 / 261218-0028: say that nothing was listed
        print(f"all our lanes busy (the probe {probe} printed no lane line: print `busy <lane>` for each busy lane, "
              "templates/site_status.example.sh, so a probe that checks no GPU cannot pass as busy)")
        return 0
    print("\n".join(idle + [ln for ln in ls if ln not in idle]) or "all our lanes busy")
    if idle and not lab:
        print(f"{len(idle)} idle lane(s) -> fill now (PROCESS.md idle order)")
    ua = unarmed()
    if ua:
        print(ua)
    try:
        print(checkers(ls))
    except Exception as e:                             # noqa: BLE001
        print(f"CHECKERS: not read ({e})")
    try:                                               # Codex use at every check (user 12-14)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import cost
        print(cost.codex_usage(24, Path.cwd().resolve()))
    except Exception as e:                             # noqa: BLE001
        print(f"Codex use: not measured ({e})")
    if lab:                                            # lab mode: no result due dates, no gate follow-ups (PI process only)
        return 0
    try:
        for ln in results():
            print(ln)
    except Exception as e:                             # noqa: BLE001
        print(f"RESULT etas: not read ({e})")
    fu = followups()
    for ln in fu[:12]:
        print(ln)
    if len(fu) > 12:
        print(f"... {len(fu) - 12} more FOLLOW-UP lines (python3 -c 'import sys; sys.path.insert(0,\"scripts\"); import watch; print(*watch.followups(), sep=chr(10))')")
    return 0


def answer_tail(out: str, n: int = 12, width: int = 1500) -> str:
    """The end of a call's answer, so a wake carries what the PI would read next: the `result` of a Claude stream /
    receipt, Codex's last agent message, else the file's last lines. '' when nothing is there. Decides nothing."""
    try:
        t = open(out, encoding="utf-8", errors="replace").read()
    except (OSError, TypeError):
        return ""
    r, err = "", False
    if out.endswith((".jsonl", ".json")):
        for ln in (t.splitlines() if out.endswith(".jsonl") else [t]):
            try:
                x = json.loads(ln)
            except ValueError:
                continue
            if not isinstance(x, dict):
                continue
            if x.get("type") == "result":
                r, err = str(x.get("result") or ""), bool(x.get("is_error"))
            it = x.get("item") or {}
            if isinstance(it, dict) and it.get("type") == "agent_message" and it.get("text"):
                r = str(it["text"])
    else:
        r = t
    lines = [ln for ln in r.strip().splitlines() if ln.strip()][-n:]
    txt = "\n".join(lines)[-width:]
    return ("(is_error) " if err else "") + txt


def idle_lanes_report() -> bool:
    """CHARTER.md says `- Idle lanes: report`: idle lanes are a Now line, never a wake (PROCESS.md 'GPU lanes')."""
    try:
        return bool(re.search(r"^\s*-\s*Idle lanes:\s*report\b", open("CHARTER.md", errors="replace").read(), re.M | re.I))
    except OSError:
        return False


REPORTED = "process/watch_reported.txt"
ENDED_AT = {}        # ended:job key -> when that run ended, as the last snapshot read it


class FirstSeen:
    """When a wait first saw a failed row that carries no end time (261219-2204: 118 old rows woke the PI again each time a
    new run's line renewed the file). The first use has no memory: only a file's last row can be new then."""
    PATH = Path("process/ended_seen.json")

    def __init__(self):
        try:
            self.d, self.new = dict(json.loads(self.PATH.read_text())), False
        except (OSError, ValueError, TypeError):
            self.d, self.new = {}, True
        self.n = -1 if self.new else len(self.d)

    def at(self, key: str, guess: float) -> float:
        return self.d.setdefault(key, guess if self.new else time.time())

    def save(self) -> None:
        if len(self.d) == self.n or not self.PATH.parent.is_dir():
            return
        try:
            tmp = self.PATH.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(self.d))
            os.replace(tmp, self.PATH)
        except OSError:
            pass


def reported_keys(base: dict) -> set:
    """ended: / released: keys a wake already printed. 12-16 (qtopics): a job's failed end line written just before
    the PI re-armed sat in the wait's baseline and woke nobody for 80 min. First use: today's keys count as reported."""
    if not os.path.exists(REPORTED):
        mark_reported(base.items())
    try:
        return set(open(REPORTED).read().splitlines())
    except OSError:
        return set()


AWAY_SEEN = "process/away_reported.json"


def _quiet_key(k: str, m: str):
    """(key, message) under which a repeated condition is remembered, or ("", "") when it is not one."""
    if k.startswith("end:end "):                       # the run id; its age or wording may change between probes
        return " ".join(k.split()[:2]), "end"
    return (k, m) if k.startswith("away:") else ("", "")


def away_quiet(k: str, m: str) -> bool:
    """An away: condition (another machine's run, Slurm unreachable) that a wake already printed with the same message
    less than 2 h ago: it does not wake again at arming (12-18: 41 away wakes a day in one project); a changed message
    or 2 h later it does. It still rides along when something else wakes. A site probe's `end <id>` line, which the probe repeats
    until an end line is written (261219-0046: 77 lines woke every new wait at once), is told once by its id and never again,
    nor rides along (261220-1632: remote steps no record closes came back with every wake)."""
    k, m = _quiet_key(k, m)
    if not k:
        return False
    try:
        m0, t0 = json.load(open(AWAY_SEEN)).get(k, ["", 0])
    except (OSError, ValueError):
        return False
    if k.startswith("end:end ") and t0:               # a probe's end line is told once: the probe repeats it for steps no record
        return True                                    # can close (261220-1632-actquant-0118: ~100 every wake, new ends buried)
    return m0 == m and time.time() - t0 < 7200


def mark_away(items) -> None:
    try:
        d = json.load(open(AWAY_SEEN)) if os.path.exists(AWAY_SEEN) else {}
    except (OSError, ValueError):
        d = {}
    d = {k: v for k, v in d.items() if time.time() - v[1] < (14 * 86400 if k.startswith("end:end ") else 86400)}
    for k, m in items:
        k, m = _quiet_key(k, m)
        if k and not (d.get(k, [""])[0] == m and (k.startswith("end:end ") or time.time() - d[k][1] < 7200)):
            d[k] = [m, time.time()]
    try:
        with open(AWAY_SEEN, "w") as fh:
            json.dump(d, fh)
    except OSError:
        pass


def mark_reported(items) -> None:
    """Record the printed wake items; a reported run end also covers the end lines its reconcile writes next."""
    keys = []
    for k, m in items:
        keys.append(k)
        if k.startswith("end:job "):
            rid = k[len("end:job "):]
            keys.append(f"ended:job {rid}")
            mm = re.match(r"run (\S+) ", m or "")
            if mm:
                keys.append(f"ended:exp {mm.group(1)}")
    try:
        old = open(REPORTED).read().splitlines() if os.path.exists(REPORTED) else []
        new = [k for k in dict.fromkeys(keys) if k.startswith(("ended:", "released:")) and k not in old]
        with open(REPORTED, "w") as fh:
            fh.write("\n".join((old + new)[-500:]) + "\n")
    except OSError:
        pass


def group_of(name: str) -> str:
    """The experiment or batch a call belongs to: E-0001/exec_p3 -> E-0001; scouts/261215-1533-40UV/gate -> the batch."""
    m = re.search(r"E-\d+|\d{6}-\d{4}-[\w.-]+?(?=/|$)", name)
    return m.group(0) if m else name


def siblings_live(ended_names) -> bool:
    """True while another tracked call of the same experiment or batch as an ended one still runs here."""
    groups = {group_of(n) for n in ended_names}
    try:
        lines = open("process/calls_running.txt").read().splitlines()
    except OSError:
        return False
    for ln in lines:
        p = ln.split()
        if len(p) < 2 or p[1] in ended_names or not pidhost(p[0])[0].isdigit() or not ours(pidhost(p[0])[1]):
            continue
        pid = pidhost(p[0])[0]
        if not ended(pid) and group_of(p[1]) in groups:
            return True
    return False


def now_section(limit: int = 1500) -> str:
    """RESEARCH.md's Now section (bounded), printed in a wake so the PI need not read it separately."""
    try:
        t = open("RESEARCH.md", errors="replace").read()
    except OSError:
        return ""
    m = re.search(r"^##+ *Now\b.*?(?=^##+ |\Z)", t, re.M | re.S)
    return (m.group(0).strip()[:limit]) if m else ""


WAKE_BUDGET = 2800          # characters of one Monitor event the PI sees (its notification cuts at ~3000)
LAST_WAKE = "process/last_wake.txt"


def _ssh_argv(host: str) -> list:
    """The command that reaches a server: this site's "Ssh <host>:" field in process/sites.md, default `ssh <host>`."""
    try:
        s = sites()
        cmd = s.field(s.mine()[1], f"Ssh {host}") or f"ssh {host}"
    except Exception:                                  # noqa: BLE001
        cmd = f"ssh {host}"
    argv = shlex.split(cmd)
    if os.path.basename(argv[0]) == "ssh":
        argv[1:1] = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
    return argv


def run_log_tail(rid: str, width: int = 500) -> str:
    """The last lines of a run's log (local, or one ssh `tail` on its server), so a failed or stalled run's wake needs
    no separate ssh call (12-16: 0.22 ssh calls per wake). '' when unknown or unreachable. Decides nothing."""
    if rid not in _TAILS:
        _TAILS[rid] = _log_tail(rid)
    return _TAILS[rid][-width:]


_TAILS = {}


def _log_tail(rid: str, n: int = 6) -> str:
    x = {}
    for f in glob.glob("experiments/*/jobs.jsonl"):
        for y in jsonl(f):
            if y.get("run_id") == rid:
                x = {**x, **y}
    path = str(x.get("end_file") or str(x.get("log", "")).split(" (")[0]).strip()
    if not path:
        return ""
    t = ""
    if os.path.exists(path):
        try:
            t = "\n".join(open(path, encoding="utf-8", errors="replace").read().splitlines()[-n:])
        except OSError:
            return ""
    else:
        w = str(x.get("where", ""))
        host = remote_host(x)
        if not host:
            return ""
        try:
            r = subprocess.run(_ssh_argv(host) + [f"tail -n {n} {shlex.quote(path)}"], capture_output=True,
                               text=True, timeout=30)
            t = r.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return ""
    return t


def decision_lines(exp: str, width: int = 300) -> list:
    """The prereg lines an ended call of the experiment is read against (Decision table, Probes needed)."""
    try:
        t = open(f"experiments/{exp}/prereg.md", errors="replace").read()
    except OSError:
        return []
    out = []
    for field in ("Decision table", "Probes needed"):
        m = re.search(rf"^\W*{field}:(.*(?:\n(?!\W*[A-Z][\w /-]*:)(?!#).*)*)", t, re.M)
        if m and m.group(1).strip():
            out.append(f"  {field}: " + " ".join(m.group(1).split())[:width])
    return out


def wake_facts(keys_msgs, cur: dict, budget=None) -> list:
    """Lines printed under the WAKE lines: each ended call's answer end (and its experiment's decision lines), the log
    end of a failed or stalled run, the lanes the probe reports now, RESEARCH.md Now. With a budget (characters) the
    answers share about half of it and Now gets what is left; without one, the full text (process/last_wake.txt)."""
    out, seen_exp = [], set()
    calls = [(k, m) for k, m in keys_msgs if k.startswith("end:call ")]
    width = 1500 if budget is None else max(300, int(budget * 0.5) // max(1, len(calls)))
    for k, m in calls:
        mm = re.search(r"full answer: (\S+\.(?:jsonl|json|md|txt))", m)
        tail = answer_tail(mm.group(1), width=width) if mm else ""
        if tail:
            out.append(f"--- {k[9:]} answer (end):\n" + "\n".join("  " + ln for ln in tail.splitlines()))
        exp = re.search(r"E-\d+", k)
        if exp and exp.group(0) not in seen_exp and "/exec_" in k:
            seen_exp.add(exp.group(0))
            out += decision_lines(exp.group(0), 300 if budget is None else 200)
    runs = [k.split(" ", 1)[1] for k, m in keys_msgs if k.startswith(("end:job ", "stall:job "))
            or (k.startswith("ended:job ") and re.search(r"ended (failed|unknown|killed)", m or ""))]
    for rid in runs[:3]:
        lt = run_log_tail(rid, width=500 if budget is None else 300)
        if lt:
            out.append(f"--- {rid} log (end):\n" + "\n".join("  " + ln for ln in lt.splitlines()))
    idle = [v for k, v in cur.items() if k.startswith("idle:")]
    out.append("--- lanes now: " + ("; ".join(idle[:8]) if idle else "no idle lane reported by the probe"))
    used = len("\n".join(out))
    lim = 1500 if budget is None else min(1500, budget - used - 250)
    now = now_section(lim) if lim >= 200 else ""
    if now:
        out.append("--- RESEARCH.md " + now)
    elif budget is not None:
        out.append(f"--- RESEARCH.md Now: in {LAST_WAKE}")
    out.append("(act on these facts; fetch only what is missing; then one message of parallel tool "
               "calls: the starts, scripts/wrap.py with every record, the re-arm; nothing to record: `--lanes` and the re-arm)")
    return out


def retire_calls(items) -> None:
    """A reported ended call leaves calls_running.txt (12-16: the PI spent 0.91 record writes per wake deleting it);
    its line goes to process/calls_ended.txt with the time, so the record stays complete."""
    names = {k[9:] for k, _ in items if k.startswith("end:call ")}
    f = Path("process/calls_running.txt")
    if not names or not f.exists():
        return
    try:
        lines = f.read_text().splitlines()
        gone = [ln for ln in lines if len(ln.split()) > 1 and ln.split()[1] in names]
        if not gone:
            return
        with open("process/calls_ended.txt", "a") as fh:
            fh.write("".join(f"{dt.datetime.now():%Y-%m-%d %H:%M} {ln}\n" for ln in gone))
        lines = f.read_text().splitlines()          # re-read: a `track` may have appended meanwhile
        f.write_text("".join(ln + "\n" for ln in lines if ln not in gone))
    except OSError:
        pass


def ride(cur) -> list:
    """Ended deferred calls, shown and retired with the next wake as ended calls."""
    return [("end:call " + k[len("defer:call "):], m) for k, m in (cur or {}).items() if k.startswith("defer:call ")]


def log_wake(items, timeout=False) -> None:
    """One line per wake in process/wake_log.jsonl: what woke it, by class, so wakes per day can be counted."""
    n = {"timeout": 1} if timeout else {}
    for k, m in items or []:
        cls = "deferred call" if "deferred" in (m or "") else k.split(" ", 1)[0].rstrip(":")
        n[cls] = n.get(cls, 0) + 1
    try:
        with open("process/wake_log.jsonl", "a") as fh:
            fh.write(json.dumps({"t": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "by": n}) + "\n")
    except OSError:
        pass


def emit(head: list, items=None, cur=None, tail=()) -> None:
    """Print one wake at once (one Monitor event) within WAKE_BUDGET; the full text goes to process/last_wake.txt."""
    tail = list(tail)
    full = head + (wake_facts(items, cur) if items is not None else []) + tail
    room = WAKE_BUDGET - len("\n".join(head + tail)) - 120
    short = head + (wake_facts(items, cur, budget=max(600, room)) if items is not None else []) + tail
    try:
        Path("process").mkdir(exist_ok=True)
        Path(LAST_WAKE).write_text("\n".join(full) + "\n")
    except OSError:
        pass
    text = "\n".join(short)
    if len(text) > WAKE_BUDGET:
        text = text[:WAKE_BUDGET - 90] + f"\n... (cut: the rest is in {LAST_WAKE})"
    print(text + f"\n--- end of wake (full text: {LAST_WAKE})", flush=True)
    log_wake(items, timeout=bool(head) and "wait ended, no event" in head[0])
    if items is not None:
        retire_calls(items)


def probe_of(rid: str) -> str:
    """`p3` of a run id `E-0007-p3-<what>`; '' when the id names no probe."""
    m = re.match(r"E-\d+-(p\w+?)(?:-|$)", rid)
    return m.group(1) if m else ""


def launched_only(name: str, msg: str) -> str:
    """The experiment of an ended probe executor that only launched: its report, written by this call, ends `status: launched` and a
    run of that probe is open. Those runs wake the PI when they end, the call's own end changes nothing (12-20: 57 wakes in 12 h
    led to no act). Anything uncertain (an old report, an error, a run id without the probe) wakes as before."""
    m = re.search(r"(E-\d+)/exec_(p\w+)$", name)
    o = re.search(r"full answer: (\S+)", msg)
    if not m or not o or answer_tail(o.group(1)).startswith("(is_error)"):
        return ""
    rep = f"experiments/{m.group(1)}/results/probes/{m.group(2)}.md"
    try:
        if os.path.getmtime(rep) < os.path.getmtime(o.group(1)) - 900:      # an earlier call's report
            return ""
        with open(rep, errors="replace") as fh:
            st = re.findall(r"status:\W*(prepared|launched|probed|failed)\b", fh.read(), re.I)   # the report ends with it
    except OSError:
        return ""
    return m.group(1) if st and st[-1].lower() == "launched" and any(
        e == m.group(1) and probe_of(r) == m.group(2) for e, r, *_ in open_runs(closed_exps())) else ""


def settle_ends(msgs: dict) -> dict:
    """Ends that need no PI turn: a local / Slurm run that ended cleanly while other runs of its probe still run.
    Their end lines are written now (reconcile), so the record is complete; the PI wakes on the probe's last end,
    on any failed or unknown end, and on everything else. Returns msgs without the settled ones."""
    msgs = {("defer:" + k[4:] if k.startswith("end:call ") and launched_only(k[9:], m) else k): m for k, m in msgs.items()}
    ends = {k: m for k, m in msgs.items() if k.startswith("end:job ")}
    if not ends:
        return msgs
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        reconcile()
    still = {(e, r) for e, r, _, _ in open_runs(closed_exps())}
    out = dict(msgs)
    for k in ends:
        rid = k[len("end:job "):]
        exp = next((e for e, r, _, _ in open_runs() if r == rid), None)
        if exp is None:
            for f in glob.glob("experiments/*/jobs.jsonl"):
                last = [x for x in jsonl(f) if x.get("run_id") == rid]
                if last:
                    exp, status = f.split("/")[1], last[-1].get("status")
                    if status == "done" and any(e == exp and probe_of(r) == probe_of(rid) for e, r in still):
                        out.pop(k)
                        SETTLED.append(f"{exp} {rid} done (end line written; other runs of {exp} {probe_of(rid)} still running)")
                    break
    return out


CHECK_SEEN = Path("process/check_seen.json")


def hourly_news(every_min: float) -> list:
    """The hourly check runs from cron (scripts/wake.py -> hourly.py --maint, its only owner since 12-20: lab researchers never ran this
    wait); the wait only delivers what it wrote to process/check_news.txt and wakes on a line not shown in the last 12 h."""
    if lab_mode():                                     # lab: the status hook's watcher and the Resume deliver it (one path)
        return []
    f, mark = Path("process/check_news.txt"), Path("process/check_news.read")
    try:
        if not f.exists() or (mark.exists() and mark.stat().st_mtime >= f.stat().st_mtime):
            return []
        lines = f.read_text(errors="replace").splitlines()[1:]
        mark.touch()
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import hourly
        quiet = re.compile(r"^(records committed|pushed|[dm]tidy started)$")
        news = hourly.unseen([ln for ln in lines if ln.strip() and not quiet.match(ln)], 12)
    except (OSError, ImportError) as e:
        return [("check:failed", f"the hourly check's news could not be read ({type(e).__name__})")]
    return [("check:" + ln, ln) for ln in news]


SETTLED = []
NOTES = []          # said in the wake itself, never before it: a line printed at start would be a Monitor event


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=3600)
    ap.add_argument("--until", help="HH:MM (optional); a wait ends after 29 min at most")
    ap.add_argument("--ok", action="append", default=[], help="substring of a known, recorded condition to ignore")
    ap.add_argument("--now", action="store_true")
    ap.add_argument("--reconcile", action="store_true", help="append end lines for ended runs, then exit")
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--lanes", action="store_true", help="the GPU checker: run the lane probe once, print every lane line")
    a = ap.parse_args(argv)
    if a.reconcile:
        return reconcile()
    if a.lanes:
        return lanes()
    if lab_mode():                                     # lab (12-21): one delivery path, hooks/status-hook.py, to the owning session
        print("lab mode: no wait. Run and call ends (ENDED), reviews, checks owed, IDLE and lasting maintenance failures (MAINT) "
              "come by themselves to this project's owning session (hooks/status-hook.py); go on with the next step or end the turn.")
        return 0
    cfg = {**CFG, **(json.loads(Path("kit.json").read_text()).get("watch", {}) if Path("kit.json").exists() else {})}
    cfg["gather_s"] = float(os.environ.get("KIT_WATCH_GATHER_S", cfg["gather_s"]))   # tests set 0
    cfg["calm_gather_s"] = float(os.environ.get("KIT_WATCH_GATHER_S", cfg["calm_gather_s"]))
    cfg["sibling_gather_s"] = float(os.environ.get("KIT_WATCH_GATHER_S", cfg["sibling_gather_s"]))
    stamp = lambda: dt.datetime.now().strftime("%H:%M")
    blanket = [s for s in a.ok if s.strip().lower().rstrip(":") in ("idle", "idle lane", "idle lanes", "shared", "gs")]
    if blanket:                                         # 12-14: `--ok idle` silenced every idle lane for hours
        NOTES.append(f"--ok {blanket} ignored: an idle lane is excused only by name (e.g. --ok 'idle gs11:0'), with its "
              "reason in Now; fill the others (PROCESS.md idle order)")
        a.ok = [s for s in a.ok if s not in blanket]
    ok = lambda k, m="": any(s in k or s in m for s in a.ok)   # a substring of the key or of the printed message
    deadline = time.time() + min(a.max, 3600)
    if a.until:
        h, m = map(int, a.until.split(":"))
        t = dt.datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)
        if t.timestamp() <= time.time():
            t += dt.timedelta(days=1)
        deadline = min(t.timestamp(), time.time() + 3600)
    if not a.now and _detached(os.getpid()):          # 12-14: detached watches; the PI reacted only hourly
        print("watch.py refused: its output goes to /dev/null, so its wake reaches no session. Start it with "
              "the Monitor tool of the PI session (timeout_ms 1800000), not with nohup / &.", file=sys.stderr)
        return 2
    capped = not a.now and deadline - time.time() > 29 * 60
    if capped:                                          # a wait is at most 30 min (templates/CLAUDE.md); 29 so it
        deadline = time.time() + 29 * 60                # prints before the Monitor's 30-min timeout ends it
        NOTES.append("wait capped at 29 min (a Monitor ends at 30)")
    base = snapshot(cfg)
    if a.now:
        print("\n".join(NOTES + [f"- {v}" for v in base.values()]) or "- nothing pending")
        return 0
    kr = Path("process/kit_rules.md")
    if kr.is_file():                                    # CLAUDE.md lines the hourly kit sync changed: said once, in this wait's wake
        NOTES.append("KIT RULES (CLAUDE.md lines changed by the kit sync; they hold from now on):\n" + kr.read_text(errors="replace").strip()[:2000])
        kr.unlink()
    base = settle_ends(base)
    first = {k: (k.startswith(("end:", "stall:", "away:")) and not ok(k, base[k]) and not away_quiet(k, base[k]))
             for k in base}
    now = [(k, base[k]) for k, v in first.items() if v]
    t_arm, seen_before = time.time(), reported_keys(base)
    unseen = [(k, m) for k, m in base.items() if k.startswith(("ended:", "released:")) and k not in seen_before
              and not ok(k, m)]
    if any(not k.startswith("end:call ") for k, _ in now):   # something else wakes now: the ended calls come along
        emit([f"WAKE {stamp()} {m}" for _, m in now + unseen + ride(base)] + NOTES, now + unseen + ride(base), base)
        mark_reported(now + unseen)
        mark_away(now)
        return 0
    # 12-16: a call that ended while the PI was still in its turn (16% of wakes came < 1.5 min after arming) starts
    # the calm gather instead of an instant wake, so it shares one wake with the next ends
    seen_idle, gather_end, t_first = {}, None, None
    idle_report = idle_lanes_report()
    got = [(k, base[k]) for k, v in first.items() if v and k.startswith("end:call ")] + unseen
    while time.time() < deadline or got:
        time.sleep(max(1, min(a.poll, (gather_end or deadline) - time.time())))
        cur = settle_ends(snapshot(cfg))
        wake = []
        for k, m in cur.items():
            if ok(k, m):
                continue
            if k.startswith("idle:"):
                if idle_report:                         # 12-16: CHARTER "Idle lanes: report" (math-first project)
                    continue
                seen_idle.setdefault(k, time.time())
                if time.time() - seen_idle[k] >= cfg["idle_min"] * 60:
                    wake.append((k, f"{m} for {cfg['idle_min']}+ min -> " + ("a ready independent question or condition can use it (LAB.md: keep questions in flight)"
                                         if lab_mode() else "fill it (PROCESS.md idle order)")))
            elif k in seen_before and ENDED_AT.get(k, t_arm) < t_arm:
                continue                                # reported, hidden while its experiment was closed, visible again
            elif k not in base and not k.startswith("defer:"):
                wake.append((k, m))
        seen_idle = {k: t for k, t in seen_idle.items() if k in cur}
        if deadline - time.time() > 480:                # it may take minutes; never past the Monitor's end
            wake += hourly_news(cfg["check_min"])
        for km in wake:                                 # 12-15: events close together wake the PI once (gather_s)
            if km[1] not in [m for _, m in got]:
                got.append(km)
        if got:                                         # only ended calls so far: gather up to calm_gather_s;
            t_first = t_first or time.time()           # a failure, run end, stall or lane keeps gather_s
            calm = all(k.startswith("end:call ") and not k.startswith("end:call plan/") for k, _ in got)   # nothing starts without it
            sib = calm and siblings_live([k[9:] for k, _ in got])     # 12-16: more calls of the same experiment / batch
            gather_end = min(deadline, t_first + (cfg["sibling_gather_s"] if sib else cfg["calm_gather_s"] if calm
                                                  else cfg["gather_s"]))
        if got and time.time() >= gather_end:
            pend = [(k, v) for k, v in cur.items() if k.startswith(("end:", "stall:", "away:")) and v not in [m for _, m in got]
                    and not ok(k, v) and not (k.startswith("end:end ") and away_quiet(k, v))]   # told ones never ride along
            pend += [x for x in ride(cur) if x[0] not in [k for k, _ in got + pend]]
            emit([f"WAKE {stamp()} {m}" for _, m in got + pend] + NOTES, got + pend, cur,
                 [f"- recorded without waking: {s}" for s in SETTLED])
            mark_reported(got + pend)
            mark_away(got + pend)
            return 0
    pend = settle_ends(snapshot(cfg))
    # 12-15: this timeout was labelled "hourly check", so a PI could run the full check at every 30-min wait end
    still = [f"- still: {v}" for k, v in pend.items() if not k.startswith(("ended:", "released:", "defer:"))]
    emit([f"WAKE {stamp()} wait ended, no event{' (29 min cap)' if capped else ''}: GPU checker, re-arm, no text"] + NOTES + [f"- recorded without waking: {s}" for s in SETTLED]
         + [f"- ended: {m}" for m in REAPED] + (still or ["- nothing pending"]) + (["--- deferred calls that ended:"]
         if ride(pend) else []), ride(pend) or None, pend)
    return 0


if __name__ == "__main__":
    sys.exit(main())
