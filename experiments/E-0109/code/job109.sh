#!/bin/bash
# job108.sh <run_id> <gpu> "<cmd>" (copy of E-0098 job17.sh): GPU must have no process and < 1 GiB used; cmd runs with env108.sh, cwd $X109. Inside container aqrl_main.
set -u
C=/SSD/actquant_rloop/work/e108_code; X=/SSD/actquant_rloop/E-0109; J=$X/jobs.jsonl; RID=$1; G=$2; CMD=$3; mkdir -p $X/logs; cd $X || exit 1
nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $G)" && { echo "GPU $G has a process"; exit 1; }
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)" -lt 1024 ] || { echo "GPU $G in use"; exit 1; }
LOG=$X/logs/$RID.log; [ ! -e $LOG ] || { echo "$LOG exists"; exit 1; }
CUDA_VISIBLE_DEVICES=$G nohup bash -c 'source /SSD/actquant_rloop/E-0109/code/env109.sh; cd $X109; s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; '"$CMD"'; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"'"$RID"'\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> '"$J"'; exit $rc' > $LOG 2>&1 < /dev/null &
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $!, \"host\": \"$(hostname -s)\"}" >> $J
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $!, \"host\": \"$(hostname -s)\"}"
