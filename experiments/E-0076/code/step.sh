#!/bin/bash
# step.sh <run_id> <gpu> "<cmd>": one job, run in the foreground of its (detached) lane; jobs.jsonl launch / submitted /
# end lines and START / EXIT log stamps (rules 4-6). Returns the workload's code.
X=/SSD/actquant_rloop/work/rloop/experiments/E-0076; J=$X/jobs.jsonl; cd $X || exit 1
RID=$1; G=$2; CMD=$3; LOG=results/logs/$RID.log; mkdir -p results/logs
REV=$(find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum | cut -c1-16)
python3 -c 'import json,sys; v=sys.argv; print(json.dumps(dict(run_id=v[1],exp="E-0076",event="launch",launched=v[2],where="local:gpu"+v[3],host=v[7],gpus=1,gpu_ids=v[3],gpu_type="RTXPro6000",log="experiments/E-0076/"+v[4],cmd=v[5],code_rev=v[6],status="running")))' "$RID" "$(date -Is)" "$G" "$LOG" "$CMD" "$REV" "$(hostname -s)" >> $J
export CUDA_VISIBLE_DEVICES=$G
bash -c 'source code/env.sh; s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; '"$CMD"'; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"'"$RID"'\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> '"$J"'; exit $rc' > $LOG 2>&1 &
P=$!
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $P, \"host\": \"$(hostname -s)\"}" >> $J
wait $P
