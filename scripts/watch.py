#!/usr/bin/env python3
"""Run ends and the GPU checker (no decisions). Run from the project root.

  python3 scripts/watch.py --reconcile     append end lines for runs that ended (sacct / scontrol / log stamps / the site probe's
                                           EXIT lines), then exit; a run's own wrapper calls it at its end, the hourly check too
  python3 scripts/watch.py --lanes         one run of the site's GPU probe (process/site_status[.<site>].sh): idle lanes first

Runs still open are read from experiments/*/jobs.jsonl (last line per run_id): Slurm ids from `job_id` or `where: slurm:<id>`, local
pids from `pid`, ssh runs (`where: ssh:<host>`) from the START / EXIT stamps in their `end_file` on the server (sites.md "Ssh <host>:"
gives the route, default `ssh <host>`). An end line is said at once to the project's owning session (lab.news, ENDED). There is no
wait any more (12-21: the kit runs as a lab only).
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path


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


def probe_path() -> str:
    try:
        return sites().probe()
    except Exception:                                  # noqa: BLE001 — an old project without sites.py
        return "process/site_status.sh" if os.path.exists("process/site_status.sh") else ""


def probe_exits() -> dict:
    """{run_id: (rc, end_epoch, None)} from the site probe's `end <run_id> ... EXIT <rc> ... <epoch>` lines: the stamp
    the probe read where this process cannot (issue 261216-2236-subset-05aa: a wake reported EXIT 0 from the probe,
    --reconcile wrote nothing and the end lines were appended the end lines by hand)."""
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


SLURM_END = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "PREEMPTED")


def scontrol(j):
    """(state, rc, elapsed_s, end_epoch) of a job that just ended, or None: sacct can be closed to users."""
    k = job(j)
    return k and (k["state"], k["rc"], int(k["end"] - k["start"]) if k["start"] and k["end"] else 0, k["end"])


def job(j):
    """{state, rc, start, end, gpus} of a job Slurm still knows, or None; gpus is what it was allocated (0 for a CPU job or one that
    never started, None when Slurm does not say or for an array, whose `hurt` says that an element failed)."""
    try:
        t = subprocess.run(["scontrol", "show", "job", str(j)], capture_output=True, text=True, timeout=30).stdout
        f = dict(re.findall(r"\b(JobState|ExitCode|StartTime|EndTime|AllocTRES|NumNodes)=(\S*)", t))
        ts = {k: dt.datetime.fromisoformat(f[k]).timestamp() if f.get(k, "")[:1].isdigit() else None for k in ("StartTime", "EndTime")}
        out = {"state": f["JobState"], "rc": int(f["ExitCode"].split(":")[0]), "start": ts["StartTime"], "end": ts["EndTime"]}
        if "ArrayJobId=" in t:                              # over when every element is
            all_ = re.findall(r"\bJobState=(\S+)", t)
            return {**out, "state": next((s for s in all_ if s not in SLURM_END), "COMPLETED"), "rc": 0, "gpus": None, "array": True,
                    "hurt": any(s in SLURM_END and s != "COMPLETED" for s in all_) or bool(re.search(r"ExitCode=(?!0:)", t))}
        g = re.search(r"gres/gpu=(\d+)", f.get("AllocTRES", ""))
        return {**out, "gpus": int(g.group(1)) if g else 0 if "AllocTRES" in f else None, **({"nodes": int(f["NumNodes"])} if f.get("NumNodes", "").isdigit() else {})}
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError):
        return None


def bare_ids(text: str) -> set:
    """The jobs `sbatch --parsable` named in a run's log: a line that is only a number (`N` or `N;cluster`) can be anything the run
    printed, so it counts only when Slurm knows it as this user's job submitted since the run's START (actquant 12-23: every job was
    submitted this way, none was seen and the wait in the queue was charged as GPU time)."""
    ids, t0 = set(re.findall(r"^(\d+)(?:;\S+)?[ \t]*$", text, re.M)), re.search(r"^START (\d+)", text, re.M)
    for _ in range(3 if ids and t0 else 0):
        try:
            r = subprocess.run(["squeue", "-u", str(os.getuid()), "-t", "all", "-h", "-o", "%A %V"], capture_output=True, text=True, timeout=30)
            if r.returncode == 0:
                return {j for j, v in (ln.split()[:2] for ln in r.stdout.splitlines() if len(ln.split()) > 1)
                        if j in ids and v[:1].isdigit() and dt.datetime.fromisoformat(v).timestamp() >= int(t0.group(1)) - 5}
        except (OSError, subprocess.TimeoutExpired, ValueError):
            pass
    return set()


def see_jobs(run: Path) -> dict:
    """One look at every Slurm job a run submitted (`Submitted batch job N` in runs/rK/log.txt, or bare_ids), kept in runs/rK/slurm.json: {id: {state,
    rc, start, end, gpus, seen, miss}}. Slurm forgets a job 5 minutes after its end and sacct can be closed, so each job is written down
    while it lives (a chain that waits for its own steps returned long after the first was forgotten: qtopics 12-23). `gone`: Slurm no
    longer knows it and its end was not seen."""
    import fcntl
    log_, f = run / "log.txt", run / "slurm.json"
    text = log_.read_text(errors="replace") if log_.is_file() and shutil.which("scontrol") else ""
    said, bare = re.findall(r"Submitted batch job (\d+)", text), bare_ids(text)
    if not said and not bare and not f.exists():
        return {}
    with (run / "slurm.lock").open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            kids = json.loads(f.read_text())
        except (OSError, ValueError):
            kids = {}
        for j in dict.fromkeys([*kids, *said, *sorted(bare)]):          # a bare number once seen as a job stays one after Slurm forgets it
            k = kids.setdefault(j, {"state": None, "miss": 0})
            if k["state"] in SLURM_END or k.get("gone"):
                continue
            s = job(j)
            if s:
                kids[j] = {**s, "seen": time.time(), "miss": 0, **({"hurt": True} if k.get("hurt") or s.get("hurt") else {})}   # an array forgets its failed element first
            elif squeue([j]) == {}:                         # Slurm answers and does not know it
                k["miss"] += 1
                k["gone"] = k["miss"] > 2
        tmp = run / f"slurm.json.{os.getpid()}"
        tmp.write_text(json.dumps(kids) + "\n")
        os.replace(tmp, f)
    return kids


GPU_READ = "for i in 1 2 3 4 5 6 7 8 9 10; do nvidia-smi --query-gpu=index,utilization.gpu,power.draw,power.limit --format=csv,noheader,nounits || exit 1; sleep 1; done"


def gpu_idle(run: Path, kids: dict, rid: str) -> list:
    """GPU IDLE lines: running jobs of a run whose GPUs did nothing in every reading for an hour (subset 12-25: a finished step that did not exit held
    a GPU for 9.7 h; Slurm says RUNNING, and a silent log is normal for many programs). Every 5 minutes ten readings, a second apart, from a step
    inside the job, which sees the job's own GPUs only; all jobs at once, nothing locked. A reading that fails says nothing, and three missed in a row begin the count anew. Once per
    job; it ends nothing. runs/rK/gpu_idle.json keeps, per job, the present spell (since, last), the longest one in seconds (most), when it last worked (busy; `asked` alone: no reading
    ever succeeded) and what was said (line). How much they worked goes to runs/rK/gpu_use.json (gpus.tally).
    Jobs on one node, no arrays."""
    import gpus
    look, need, f, now = float(os.environ.get("KIT_GPU_LOOK", 300)), float(os.environ.get("KIT_GPU_IDLE", 3600)), run / "gpu_idle.json", time.time()
    try:
        rec = json.loads(f.read_text())
    except (OSError, ValueError):
        rec = {}
    due = [j for j, k in kids.items() if k["state"] == "RUNNING" and k.get("gpus") and k.get("nodes") == 1 and not k.get("array")
           and now - max(rec.get(j, {}).get("asked", 0), k.get("start") or now) >= look]
    if not due or not shutil.which("srun"):
        return []
    ps = {j: subprocess.Popen(["srun", f"--jobid={j}", "--overlap", "-N1", "-n1", "-c1", "-t1", "bash", "-c", GPU_READ], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) for j in due}
    out, end = [], now + 40
    for j, p in ps.items():
        r = rec.setdefault(j, {})
        r["asked"] = now
        try:
            v = gpus.readings(p.communicate(timeout=max(1, end - time.time()))[0])
        except subprocess.TimeoutExpired:
            p.terminate()
            continue
        if p.returncode or len(v) != kids[j]["gpus"] or any(len(x) != 10 for x in v.values()):
            continue
        gpus.tally(run, now, {j: v})
        gpus.stack(run, v, ["srun", f"--jobid={j}", "--overlap", "-N1", "-n1", "-c1", "-t3", "bash", "-c"], kids[j].get("start") or now)
        if any(u for x in v.values() for u, _ in x):
            r.pop("since", None)
            r["busy"] = now
            continue
        if "since" not in r or now - r["last"] > 3.5 * look:
            r["since"] = now
        r["last"], r["most"] = now, max(r.get("most", 0), int(now - r["since"]))
        if now - r["since"] >= need and "line" not in r:
            r["line"] = (f"GPU IDLE {rid} job {j}: Slurm says RUNNING, but its GPU did nothing in any reading since {time.strftime('%m-%d %H:%M', time.localtime(r['since']))}: a step may hang. "
                         f"Look inside (`srun --jobid={j} --overlap ps aux`, its log) and end it, or let it go on if it is at work without the GPU")
            out.append(r["line"])
    tmp = run / f"gpu_idle.json.{os.getpid()}"
    tmp.write_text(json.dumps(rec) + "\n")
    os.replace(tmp, f)
    return out


def took(run: Path) -> float:
    """When a run got its cards (START in its log, after its wait in line); now when that is not known: then nothing on them is taken for its own."""
    with (run / "log.txt").open(errors="replace") as f:
        m = re.search(r"^START (\d+)$", f.read(20000), re.M)
    return float(m[1]) if m else time.time()


def cards_work(run: Path, on: list, after: float) -> float:
    """How much the cards a run holds on our own servers (`on`: host:gpu, known once it holds them) work, one look every 5 minutes (gpus.work, shared), into
    runs/rK/gpu_use.json. `after`: the last look counted, or when it took them; returns the new one."""
    import gpus
    held: dict = {}
    for h, i in (x.split(":") for x in on or [] if ":" in x):
        held.setdefault(h, []).append(int(i))
    new = after
    for h, ids in held.items():
        t, seen = gpus.work(h, after)
        if mine := {i: seen[i] for i in ids if len(seen.get(i, [])) > 1}:
            gpus.tally(run, t, {h: mine})
            gpus.stack(run, mine, gpus.there(h), took(run))
        new = max(new, t)
    return new


def lab_gpus(x: dict) -> float:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import lab
    return lab.gpus(x)


def jobs_over(kids: dict) -> bool:
    return all(k["state"] in SLURM_END or k.get("gone") for k in kids.values())


def jobs_end(kids: dict, rc, gpus: float = 0) -> dict:
    """The end of a run from its own command's exit code (None: not seen) and all its jobs: failed when any of them failed, done only
    when every end was seen; gpu_h is the sum of what each job was allocated (a job cancelled before it started: 0). One job whose hours are
    not known leaves out gpu_h and start: the run's reservation then counts, never a guess."""
    bad = [k for k in kids.values() if k.get("hurt") or k["state"] in SLURM_END and (k["state"] != "COMPLETED" or k["rc"])]
    lost = rc is None or any(k.get("gone") for k in kids.values())
    row = {"status": "failed" if rc or bad else "unknown" if lost else "done", "rc": rc or (bad[0]["rc"] or 1 if bad else None if lost else 0),
           "slurm": {j: "GONE" if k.get("gone") else k["state"] for j, k in kids.items()}, "from": "slurm.json",
           "end": int(max([k["end"] for k in kids.values() if k.get("end") and not k.get("gone")] or [time.time()]))}
    ran = [k for k in kids.values() if k.get("start") and k.get("end") and k["end"] > k["start"]]
    if any(k.get("gone") or k.get("array") for k in kids.values()):
        return row
    if any(k.get("gpus") is None for k in kids.values()):   # this Slurm does not say how many GPUs: one job had the run's
        if len(kids) > 1 or not gpus:
            return row
        ran = [{**k, "gpus": gpus} for k in ran]
    return {**row, **({"start": int(min(k["start"] for k in ran))} if ran else {}),
            "gpu_h": round(sum(k["gpus"] * (k["end"] - k["start"]) for k in ran) / 3600, 4)}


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


def withdrawn(x: dict) -> bool:
    """A run queued behind another `--on` run that ended before it got its GPUs: its wrapper said so, or is gone, and its log has no START."""
    try:
        t = open(x["log"], encoding="utf-8", errors="replace").read()
    except (OSError, KeyError):
        return False
    return bool(re.match(r"QUEUED \S+ \d+$", t, re.M)) and not re.search(r"^START \d", t, re.M) and (
        bool(re.search(r"^CANCELLED \d+$", t, re.M)) or ours(x.get("host")) and str(x.get("pid", "")).isdigit() and not group_alive(str(x["pid"])))


def reconcile():
    """Append end lines for runs that have ended (Slurm job left the queue, local pid gone, or the log carries its EXIT
    stamp, or an ssh run's `end_file` on its server does), from sacct or the log stamps; nothing found -> "unknown".
    Never edits a line. Prints what it wrote and what still runs."""
    import fcntl
    lk = open("process/reconcile.lock", "a") if os.path.isdir("process") else None
    if lk:
        fcntl.flock(lk, fcntl.LOCK_EX)                 # one writer at a time (a run's exit and the hourly check): no duplicate ends
    wrote, still = [], []

    def tell(line: dict, f: str) -> None:
        with open(f, "a") as fh:
            fh.write(json.dumps(line) + "\n")
        wrote.append(f"{line['exp']} {line['run_id']} -> {line['status']} rc={line.get('rc')} ({line['from']})")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import lab
        for ln in lab.end_news(line["run_id"]):          # said at once to the owning session (hooks/status-hook.py); runs launched together: with the last of them
            lab.news(ln)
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
        rd = Path(x["log"]).parent if x.get("log") else None
        mine = ours(x.get("host"))
        if withdrawn(x):
            t = int(time.time())
            tell({"run_id": rid, "exp": exp, "event": "end", "by": "watch.py --reconcile", "status": "cancelled", "rc": 75, "start": t, "end": t, "gpu_h": 0, "from": "log: QUEUED, never START"}, f)
            continue
        if rd and rd.parent.name == "runs" and not x.get("job_id"):   # a lab run that submitted jobs: its end is all of theirs
            back = rd / "returned"                                    # the command's own exit code, written by its wrapper (an EXIT in the log can be a step's)
            if mine and not back.exists() and group_alive(str(x.get("pid", ""))):
                still.append(f"{exp} {rid}")
                continue
            try:
                kids = see_jobs(rd) if mine else json.loads((rd / "slurm.json").read_text())
            except (OSError, ValueError):
                kids = {}
            if kids and (mine or back.exists()):
                if jobs_over(kids):
                    rc = back.read_text().strip() if back.exists() else ""
                    tell({"run_id": rid, "exp": exp, "event": "end", "by": "watch.py --reconcile",
                          **jobs_end(kids, int(rc) if rc else None, lab_gpus(x))}, f)
                else:
                    still.append(f"{exp} {rid}")
                continue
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
        line = {"run_id": rid, "exp": exp, "event": "end", "by": "watch.py --reconcile"}
        src = "sacct"
        sa = sacct(ids[rid]) if rid in ids else None
        if not sa and rid in ids:
            sa, src = scontrol(ids[rid]), "scontrol"
        if sa and sa[0] == "COMPLETED" and sa[1] == 0 and le and le[0]:    # the job ended well, the command that submitted it did not
            sa = (sa[0], le[0], *sa[2:])                                   # (issue 261223-0819): its own exit code is the run's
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
            line.update(status="unknown", seen=time.time(), **{"from": "nothing: no sacct record, no EXIT stamp in the log"})
        g = str(x.get("gpus", ""))
        if rid in ids and not sa and line.get("from") == "log" and line.get("end", 0) - line.get("start", 0) < 120:
            # a wrapper that ended within two minutes only submitted: its times are the submission's, not the job's
            line.pop("start", None)
            line.update(status="failed" if line["rc"] else "unknown", hours_note="no Slurm accounting; the log is the submit wrapper's, not the job's")
        if g.isdigit() and line.get("start") and line.get("end"):
            line["gpu_h"] = round(int(g) * (line["end"] - line["start"]) / 3600, 4)
        tell(line, f)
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


#                                (12-14: it set off 28 re-gates of closed batches within 21 min)


def lanes() -> int:
    """The GPU checker: one run of this machine's probe; idle lanes first. Exit 1 when the project has no probe. Also the kit when its
    sync stopped and the user memory cap holding model calls."""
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
    kb = kit_behind()
    if kb:
        print(kb)
    import gpus
    own, ours = gpus.lanes()                           # our servers: looked at here, a project's own probe never speaks for them
    if not probe and own:
        print("\n".join(sorted(own, key=lambda ln: not ln.startswith("idle"))))
        return 0
    if not probe:
        print("NO GPU PROBE: our lanes are unchecked -> write process/site_status.sh (templates/site_status.example.sh)")
        return 1
    try:
        out = subprocess.run(["bash", probe], capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"GPU PROBE FAILED ({probe}): {e}")
        return 1
    ls = own + [ln.strip() for ln in out.splitlines() if ln.strip() and not ((m := re.match(r"\s*(?:idle|busy) ([\w.-]+):", ln)) and ours(m.group(1)))]
    if not ls:                                        # 261213-1940 / 261218-0028: say that nothing was listed
        print(f"all our lanes busy (the probe {probe} printed no lane line: print `busy <lane>` for each busy lane, "
              "templates/site_status.example.sh, so a probe that checks no GPU cannot pass as busy)")
        return 0
    idle = [ln for ln in ls if ln.startswith("idle")]
    print("\n".join(idle + [ln for ln in ls if ln not in idle]))
    return 0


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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reconcile", action="store_true", help="append end lines for ended runs, then exit")
    ap.add_argument("--lanes", action="store_true", help="the GPU checker: run the lane probe once, print every lane line")
    a, _ = ap.parse_known_args(argv)
    if a.reconcile:
        return reconcile()
    if a.lanes:
        return lanes()
    print("No wait any more (12-21: the kit runs as a lab only). Run and call ends (ENDED), reviews, checks owed, IDLE and lasting "
          "maintenance failures (MAINT) come by themselves to this project's owning session (hooks/status-hook.py).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
