#!/bin/bash
# actquant site cleanup (PROCESS.md hourly check and every close). Deletes only what this project created and nothing
# reads any more; skips experiments with an open run. Prints one line per place.
set -u
ROOT=$(pwd)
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
is_removable() { echo "$removable" | grep -qx "$1"; }
gone() { python3 "$ROOT/scripts/unused.py" "$@" && rm -rf -- "$@"; }   # never deletes what is in use
# 1. scratch folders of closed experiments (site_notes: executors work in results/tmp/)
for e in $removable; do
  d="$ROOT/experiments/$e/results/tmp"; [ -d "$d" ] && s=$(du -sh "$d" | cut -f1) && gone "$d" && echo "tmp $d $s"
done
# 2. our job temp files on the login node older than a day
n=0; for f in $(find /tmp -maxdepth 1 -user "${USER:-$(id -un)}" -name 'aqrl_*' -mtime +1 2>/dev/null); do gone "$f" && n=$((n + 1)); done; echo "tmp /tmp/aqrl_*: $n removed (in-use kept)"
# 3. one-off venvs made for an experiment, once it is closed (name -> experiment)
for pair in "tf4cpu:E-0045" "tf5cpu:E-0045"; do v=/login2-data/leesangjun/venvs/${pair%%:*}; e=${pair##*:}
  is_removable "$e" || continue
  [ -d "$v" ] && s=$(du -sh "$v" | cut -f1) && gone "$v" && echo "venv $v $s"
done
exit 0
