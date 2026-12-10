#!/bin/bash
# bash code/job.sh <run_id> <gpu> <cmd...>: launch line, detached job with stamps and its own end line, submitted line
set -e
cd /SSD/actquant_rloop/work/rloop/experiments/E-0079; source code/env.sh
RID=$1; GPU=$2; shift 2; J=$E79/jobs.jsonl; LOG=results/logs/$RID.log; CMD="$*"
REV=$(find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
python -c 'import json,sys;r,g,l,c,v=sys.argv[1:];print(json.dumps(dict(run_id=r,exp="E-0079",where="local:gpu"+g,gpus=1,gpu_ids=g,gpu_type="RTX PRO 6000 Blackwell",log="experiments/E-0079/"+l,cmd=c,code_rev=v,status="running")))' "$RID" "$GPU" "$LOG" "$CMD" "$REV" >> $J
export CUDA_VISIBLE_DEVICES=$GPU
nohup bash -c "s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; $CMD; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$RID\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $J; exit \$rc" > $LOG 2>&1 &
PID=$!
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $PID, \"host\": \"$(hostname -s)\"}" >> $J
echo "launched $RID pid $PID"
