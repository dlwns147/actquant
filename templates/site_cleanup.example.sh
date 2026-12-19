#!/bin/bash
# Copy to process/site_cleanup.sh (or site_cleanup.<site>.sh per machine) and fill in the project's places.
# scripts/hourly.py runs it at every regular check and hourly between them; the PI also runs it at every experiment close (PROCESS.md). It deletes only what THIS project created and nothing still reads; it prints
# one line per place with the space freed. Never point it at shared folders, another project's or session's files,
# or anything a running or paused experiment uses (only experiments in $removable below).
set -u
ROOT=$(pwd)
# Experiments whose files may be removed: closed (knowledge/outcomes.jsonl) AND finished (report.md status done /
# failed / infeasible) AND no open run in jobs.jsonl AND no live call naming it. A paused experiment (runs stopped,
# report.md still running / blocked) is NOT finished: its remote copy and partial results stay.
removable=$(python3 - <<'PY'
import glob, json, os, re
def lines(f):
    try:
        for ln in open(f):
            try:
                yield json.loads(ln)
            except ValueError:
                pass
    except OSError:
        return
closed = {o.get("exp") for o in lines("knowledge/outcomes.jsonl")}
live = set()
if os.path.exists("process/calls_running.txt"):
    for ln in open("process/calls_running.txt"):
        p = ln.split()
        pid, _, host = (p[0] if p else "").partition("@")
        if len(p) < 2 or not pid.isdigit():
            continue
        if host and host != os.uname().nodename.split(".")[0]:
            live |= set(re.findall(r"E-\d+", ln))     # a call on another site: count it as live
            continue
        try:
            os.kill(int(pid), 0)
            live |= set(re.findall(r"E-\d+", ln))
        except OSError:
            pass
for d in sorted(glob.glob("experiments/*/")):
    e = d.split("/")[1]
    if e not in closed or e in live:
        continue
    last = {}
    for x in lines(d + "jobs.jsonl"):
        if x.get("run_id"):
            last[x["run_id"]] = {**last.get(x["run_id"], {}), **x}
    if any(x.get("status") in (None, "running", "launched") for x in last.values()):
        continue
    try:
        st = re.search(r"^status:\s*(\S+)", open(d + "report.md").read(), re.M).group(1)
    except (OSError, AttributeError):
        continue                                    # no readable status: keep
    if st in ("done", "failed", "infeasible"):
        print(e)
PY
)

freed() { du -sh "$1" 2>/dev/null | cut -f1; }
# Every delete goes through gone(): nothing still open, running from, named by an open run / live call, or changed in
# the last 30 min is removed (scripts/unused.py; hourly.py refuses a cleanup script that does not use it).
gone() { python3 "$ROOT/scripts/unused.py" "$@" && rm -rf -- "$@"; }                       # local paths
rgone() { local h=$1; shift; python3 "$ROOT/scripts/unused.py" --ssh "$h" "$@" && $h "rm -rf -- $(printf '%q ' "$@")"; }   # on a server

# 1. Our temporary files older than a day (pick the folders your calls write to).
for d in "$ROOT/tmp" "/tmp/${USER:-$(id -un)}-project-name"; do
  [ -d "$d" ] || continue
  n=0; for f in $(find "$d" -mindepth 1 -maxdepth 1 -mtime +1); do gone "$f" && n=$((n + 1)); done
  echo "tmp $d: $n entries older than 1 day removed (in-use ones kept)"
done

# 2. Copies of finished experiments on another server (example: a remote working copy per experiment).
# for e in $removable; do
#   rgone "ssh server-a" "/remote/project/experiments/$e" && echo "remote copy of $e removed"; done

# 3. Task-only assets of finished experiments (models, datasets, checkpoints named after the experiment).
# for e in $removable; do for f in /assets/project/${e}_*; do [ -e "$f" ] && s=$(freed "$f") && gone "$f" && echo "asset $f $s"; done; done

# 4. Caches this project made (pip / model downloads in a project cache folder), when over a size you choose.
exit 0
