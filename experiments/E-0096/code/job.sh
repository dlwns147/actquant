#!/bin/bash
# job.sh <run_id> <gpu> "<cmd>": one detached job; launch line first, START / EXIT stamps, end line (rules 4-6). Refuses a GPU with a compute process or >= 1 GiB used.
set -u
X=/SSD/actquant_rloop/work/rloop/experiments/E-0096; J=$X/jobs.jsonl; RID=$1; G=$2; CMD=$3; cd $X || exit 1
nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $G)" && { echo "GPU $G has a process"; exit 1; }
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)" -lt 1024 ] || { echo "GPU $G in use"; exit 1; }
LOG=$X/results/logs/$RID.log; mkdir -p $X/results/logs
REV=$(find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
python3 -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],exp="E-0096",event="launch",launched=a[2],where="local:gpu"+a[3],host=a[6],gpus=len(a[3].split(",")),gpu_ids=a[3],gpu_type="RTXPro6000",log=a[4],cmd=a[7],code_rev=a[5],status="running")))' "$RID" "$(date -Is)" "$G" "$LOG" "$REV" "$(hostname -s)" "$CMD" >> $J
CUDA_VISIBLE_DEVICES=$G nohup bash -c 'source code/env.sh; cd $TF5; s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; '"$CMD"'; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"'"$RID"'\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> '"$J"'; exit $rc' > $LOG 2>&1 < /dev/null &
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $!, \"host\": \"$(hostname -s)\"}" >> $J
echo "$RID $!"
