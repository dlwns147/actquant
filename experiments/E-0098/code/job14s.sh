#!/bin/bash
# job14s.sh <run_id> <gpu> "<cmd>": job14.sh WITHOUT the free-GPU check, for a short test that shares a GPU with this call's own running chain
# (never another user's GPU). Inside aqrl_main. Same log / jobs.jsonl lines as job14.sh.
set -u
X=/SSD/actquant_rloop/work/rloop/experiments/E-0098; C=/SSD/actquant_rloop/work/e98j_code; J=$X/jobs.jsonl; RID=$1; G=$2; CMD=$3; cd $X || exit 1
LOG=$X/results/logs/$RID.log; mkdir -p $X/results/logs; [ ! -e $LOG ] || { echo "$LOG exists"; exit 1; }
REV=$(cd $C && find code -type f | grep -v __pycache__ | sort | xargs sha256sum | sha256sum | cut -c1-16)
python3 -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],exp="E-0098",event="launch",launched=a[2],where="local:gpu"+a[3],host=a[6],gpus=1,gpu_ids=a[3],gpu_type="RTXPro6000",log=a[4],cmd=a[7],code_rev=a[5],status="running")))' "$RID" "$(date -Is)" "$G" "$LOG" "$REV" "$(hostname -s)" "$CMD" >> $J
CUDA_VISIBLE_DEVICES=$G nohup bash -c 'source '$C'/code/env_x14.sh; cd $TF5; s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; '"$CMD"'; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"'"$RID"'\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> '"$J"'; exit $rc' > $LOG 2>&1 < /dev/null &
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $!, \"host\": \"$(hostname -s)\"}" >> $J
echo "$RID $!"
