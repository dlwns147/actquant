#!/bin/bash
# usage: bash code/job.sh <run_id> <gpu_id> <cmd...>   (run from experiments/E-0070; rules 4-6: launch line, detached
# job with START / EXIT stamps and its own end line, then the submitted line with pid and host)
# WAIT=1: after the submitted line, wait for the job (it is this script's own child, so `wait` reaps it; no pid
# polling) and return 0 whatever its rc (its end line records the rc). Used by launch.sh to chain jobs sequentially
# inside one detached chain script. JOBS / LOGDIR override jobs.jsonl / results/logs (only for the chain self-test).
set -e
cd /SSD/actquant_rloop/work/rloop/experiments/E-0070
source code/env.sh
RID=$1; GPU=$2; shift 2
J=${JOBS:-$E70/jobs.jsonl}; LOG=${LOGDIR:-results/logs}/$RID.log; CMD="$*"
REV=$(find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
python - "$RID" "$GPU" "$LOG" "$CMD" "$REV" >> $J <<'PY'
import json, sys, datetime
r, g, log, cmd, rev = sys.argv[1:]
print(json.dumps(dict(run_id=r, exp="E-0070", event="launch", launched=datetime.datetime.now().isoformat(timespec="seconds"),
      where=f"local:gpu{g}", gpus=1, gpu_ids=g, gpu_type="RTX PRO 6000 Blackwell", log=log if log.startswith("/") else f"experiments/E-0070/{log}",
      cmd=cmd, code_rev=rev, status="running")))
PY
export CUDA_VISIBLE_DEVICES=$GPU
nohup bash -c "s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; $CMD; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$RID\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $J; exit \$rc" > $LOG 2>&1 &
PID=$!
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $PID, \"host\": \"$(hostname -s)\"}" >> $J
echo "launched $RID pid $PID"
if [ "${WAIT:-0}" = 1 ]; then wait $PID || true; echo "ended $RID"; fi
