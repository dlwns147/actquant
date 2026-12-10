#!/bin/bash
# job.sh <run_id> <gpu_id> <mem_gib|0> <after_pid|0> "<cmd>"  — one detached local job on gs15 (rules 4-6).
# Launch line in jobs.jsonl first, then nohup start (START / EXIT stamps; the job appends its own end line), then the
# submitted line (pid, host). <after_pid>: the job first waits until that pid has exited (a lane on one GPU).
# <mem_gib>: exported as E68_MEM_GIB; the python runners cap their allocator to it (set_per_process_memory_fraction).
set -u
X=/SSD/actquant_rloop/work/rloop/experiments/E-0083
J=$X/jobs.jsonl
RID=$1; G=$2; MEM=$3; AFTER=$4; CMD=$5
cd $X || exit 1
mkdir -p $X/results/logs
LOG=results/logs/$RID.log
REV=$(find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum | cut -c1-16)
HOST=$(hostname -s)
python3 -c 'import json,sys; print(json.dumps(dict(run_id=sys.argv[1], exp="E-0083", event="launch", launched=sys.argv[2], where="local:gpu"+sys.argv[3], host=sys.argv[7], gpus=1, gpu_ids=sys.argv[3], gpu_type="RTXPro6000", mem_cap_gib=float(sys.argv[8]), after_pid=int(sys.argv[9]), log=sys.argv[4], cmd=sys.argv[5], code_rev=sys.argv[6], status="running")))' \
  "$RID" "$(date -Is)" "$G" "$LOG" "$CMD" "$REV" "$HOST" "$MEM" "$AFTER" >> $J
CUDA_VISIBLE_DEVICES=$G E68_MEM_GIB=$MEM nohup bash -c 'while [ '"$AFTER"' != 0 ] && kill -0 '"$AFTER"' 2>/dev/null; do sleep 30; done; source code/env.sh; s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES MEM_GIB=$E68_MEM_GIB"; '"$CMD"'; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"'"$RID"'\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> '"$J"'; exit $rc' > $LOG 2>&1 &
PID=$!
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $PID, \"host\": \"$HOST\"}" >> $J
echo "$PID"
