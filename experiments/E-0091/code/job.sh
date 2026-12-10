#!/bin/bash
# job.sh <run_id> <gpu> <dense|hybrid> "<cmd>": one detached job (cwd = tf5 tree), jobs.jsonl launch line first, START / EXIT stamps,
# end line appended by the job itself (rules 4-6; from E-0085 job.sh).
set -u
X=/SSD/actquant_rloop/work/rloop/experiments/E-0091; J=$X/jobs.jsonl; RID=$1; G=$2; ENVF=$X/code/env_$3.sh; CMD=$4
cd $X || exit 1
LOG=$X/results/logs/$RID.log; mkdir -p $X/results/logs
REV=$(find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
python3 -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],exp="E-0091",event="launch",launched=a[2],where="local:gpu"+a[3],host=a[7],gpus=1,gpu_ids=a[3],gpu_type="RTXPro6000",log=a[4],cmd=a[5],code_rev=a[6],status="running")))' "$RID" "$(date -Is)" "$G" "$LOG" "$CMD" "$REV" "$(hostname -s)" >> $J
CUDA_VISIBLE_DEVICES=$G nohup bash -c 'source '"$ENVF"'; cd $TF5; s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; '"$CMD"'; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"'"$RID"'\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> '"$J"'; exit $rc' > $LOG 2>&1 < /dev/null &
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $!, \"host\": \"$(hostname -s)\"}" >> $J
echo "$RID $!"
