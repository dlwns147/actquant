#!/bin/bash
# launch_one.sh <run_id> <gpu_id> "<cmd>"  — one detached local job on gs15 (rules 4-6), from E-0059's launch_one.sh:
# launch line in jobs.jsonl first, then nohup start with START / EXIT stamps and an end line appended by the job
# itself, then the submitted line (pid, host). Commands run inside the experiment folder with code/env61.sh sourced.
set -u
ROOT=/SSD/actquant_rloop/work/rloop
E=E-0061
X=$ROOT/experiments/$E
J=$X/jobs.jsonl
RID=$1; G=$2; CMD=$3
cd $X || exit 1
mkdir -p $X/results/logs
LOG=results/logs/$RID.log
REV=$(cd $X && find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum | cut -c1-16)
HOST=$(hostname -s)
python3 -c 'import json,sys; print(json.dumps(dict(run_id=sys.argv[1], exp="E-0061", event="launch", launched=sys.argv[2], where="local:gpu"+sys.argv[3], host=sys.argv[7], gpus=1, gpu_ids=sys.argv[3], gpu_type="RTXPro6000", stack="tf5", attn="sdpa", log=sys.argv[4], cmd=sys.argv[5], code_rev=sys.argv[6], status="running")))' \
  "$RID" "$(date -Is)" "$G" "$LOG" "$CMD" "$REV" "$HOST" >> $J
CUDA_VISIBLE_DEVICES=$G nohup bash -c 'source code/env61.sh; s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; '"$CMD"'; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"'"$RID"'\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> '"$J"'; exit $rc' > $LOG 2>&1 &
PID=$!
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $PID, \"host\": \"$HOST\"}" >> $J
echo "started $RID pid $PID gpu $G rev $REV log $LOG"
