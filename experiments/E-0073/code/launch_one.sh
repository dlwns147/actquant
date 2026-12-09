#!/bin/bash
# usage: launch_one.sh <run_id> <gpu> <cmd...>: appends the jobs.jsonl launch line, starts job.sh, appends the pid line.
E=/SSD/actquant_rloop/work/rloop/experiments/E-0073
RID=$1; GPU=$2; shift 2
LOG=$E/results/logs/$RID.log
mkdir -p $E/results/logs
REV=$(git -C /SSD/actquant_rloop/work/rloop rev-parse --short HEAD)
CH=$(cd $E && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
python3 - "$RID" "$GPU" "$LOG" "$*" "$REV" "$CH" <<'PY' >> $E/jobs.jsonl
import json, sys
r, g, l, c, rev, ch = sys.argv[1:]
print(json.dumps({"run_id": r, "where": f"local:gpu{g}", "gpus": 1, "gpu_ids": g, "gpu_type": "RTX PRO 6000 Blackwell",
                  "log": l, "cmd": c, "code_rev": f"{rev} code_sha {ch}", "status": "running"}))
PY
PID=$(bash $E/code/job.sh "$RID" "$GPU" "$LOG" "$*")
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $PID, \"host\": \"$(hostname -s)\"}" >> $E/jobs.jsonl
echo "$RID pid $PID log $LOG"
