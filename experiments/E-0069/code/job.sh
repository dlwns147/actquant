#!/bin/bash
# usage: bash code/job.sh <run_id> <gpu_id> <cmd...>   (run from experiments/E-0069; rules 4-6: launch line, detached
# job with START / EXIT stamps and its own end line, then the submitted line with pid and host)
set -e
cd /SSD/actquant_rloop/work/rloop/experiments/E-0069
source code/env.sh
RID=$1; GPU=$2; shift 2
J=$E69/jobs.jsonl; LOG=results/logs/$RID.log; CMD="$*"
REV=$(find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
python - "$RID" "$GPU" "$LOG" "$CMD" "$REV" >> $J <<'PY'
import json, sys, datetime
r, g, log, cmd, rev = sys.argv[1:]
print(json.dumps(dict(run_id=r, exp="E-0069", event="launch", launched=datetime.datetime.now().isoformat(timespec="seconds"),
      where=f"local:gpu{g}", gpus=1, gpu_ids=g, gpu_type="RTX PRO 6000 Blackwell", log=f"experiments/E-0069/{log}",
      cmd=cmd, code_rev=rev, status="running")))
PY
export CUDA_VISIBLE_DEVICES=$GPU
nohup bash -c "s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; $CMD; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$RID\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $J; exit \$rc" > $LOG 2>&1 &
PID=$!
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $PID, \"host\": \"$(hostname -s)\"}" >> $J
echo "launched $RID pid $PID"
