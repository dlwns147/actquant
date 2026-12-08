#!/bin/bash
# job.sh <run_id> <gpu_id> <cmd...> — rules 4-6: jobs.jsonl launch line (before), detached job with START/EXIT stamps
# and its own end line, then the "submitted" line with pid and host. Runs on this container (gs15), from the project root.
set -u
P=/SSD/actquant_rloop/work/rloop; E=E-0049; J=$P/experiments/$E/jobs.jsonl
RID=$1; G=$2; shift 2; CMD="$*"
cd $P || exit 1
LOG=experiments/$E/results/logs/$RID.log
REV=$(cd experiments/$E && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
python3 -c 'import json,sys; print(json.dumps(dict(run_id=sys.argv[1], exp="E-0049", event="launch", launched=sys.argv[2], where="local:gpu"+sys.argv[3], host=sys.argv[7], gpus=1, gpu_ids=sys.argv[3], gpu_type="RTXPro6000", stack="tf5", attn="sdpa", log=sys.argv[4], cmd=sys.argv[5], code_rev=sys.argv[6], status="running")))' \
  "$RID" "$(date -Is)" "$G" "$LOG" "$CMD" "$REV" "$(hostname -s)" >> $J
CUDA_VISIBLE_DEVICES=$G nohup bash -c 's=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; '"$CMD"'; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"'"$RID"'\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> '"$J"'; exit $rc' > $LOG 2>&1 < /dev/null &
PID=$!
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $PID, \"host\": \"$(hostname -s)\"}" >> $J
echo "started $RID gpu $G pid $PID rev $REV"
