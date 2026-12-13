#!/bin/bash
# job111.sh <run_id> <gpu> "<cmd>" (copy of E-0110 job110.sh; ENVF = env111.sh (vLLM) or envpk111.sh (engine)): GPU must have no process and < 1 GiB used; cmd runs with $ENVF, cwd $X111. Inside container aqrl_main.
set -u
ENVF=${ENVF:-env111.sh}
C=/SSD/actquant_rloop/E-0111; X=/SSD/actquant_rloop/E-0111; J=$X/jobs.jsonl; RID=$1; G=$2; CMD=$3; mkdir -p $X/logs; cd $X || exit 1
nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $G)" && { echo "GPU $G has a process"; exit 1; }
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)" -lt 1024 ] || { echo "GPU $G in use"; exit 1; }
LOG=$X/logs/$RID.log; [ ! -e $LOG ] || { echo "$LOG exists"; exit 1; }
CUDA_VISIBLE_DEVICES=$G nohup bash -c 'source '$C'/code/'"$ENVF"'; cd $X111; s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; '"$CMD"'; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"'"$RID"'\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> '"$J"'; exit $rc' > $LOG 2>&1 < /dev/null &
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $!, \"host\": \"$(hostname -s)\"}" >> $J
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $!, \"host\": \"$(hostname -s)\"}"
