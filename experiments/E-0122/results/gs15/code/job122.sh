#!/bin/bash
# job118.sh <run_id> <gpu> "<cmd>" (copy of E-0111 job111.sh, E-0122 paths): GPU must have no process and < 1 GiB used; runs inside aqrl_main with ${ENVF:-env122v.sh}, cwd $X122.
set -u
C=/SSD/actquant_rloop/E-0122; X=$C; J=$X/jobs.jsonl; RID=$1; G=$2; CMD=$3; mkdir -p $X/logs; cd $X || exit 1
nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $G)" && { echo "GPU $G has a process"; exit 1; }
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)" -lt 1024 ] || { echo "GPU $G in use"; exit 1; }
LOG=$X/logs/$RID.log; [ ! -e $LOG ] || { echo "$LOG exists"; exit 1; }
CUDA_VISIBLE_DEVICES=$G nohup bash -c 'source '$C'/code/${ENVF:-env122v.sh}; cd $X122; s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; '"$CMD"'; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"'"$RID"'\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> '"$J"'; exit $rc' > $LOG 2>&1 < /dev/null &
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $!, \"host\": \"$(hostname -s)\", \"gpu\": $G}" >> $J
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $!, \"host\": \"$(hostname -s)\", \"gpu\": $G}"
