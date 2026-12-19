#!/bin/bash
# job159.sh <run_id> <gpu> <envfile> "<cmd>" (inside aqrl_main). Refuses a GPU with >= 100 MiB used. Detached; START / EXIT stamps + jobs.jsonl started/end lines.
X=/SSD/actquant_rloop/E-0168; J=$X/jobs.jsonl; RID=$1; GPU=$2; ENVF=$3; CMD=$4; mkdir -p $X/logs
u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU | tr -d ' ')
[ "$u" -lt "${MAXMIB:-100}" ] || { echo "GPU $GPU shows $u MiB"; exit 1; }
LOG=$X/logs/$RID.log; [ ! -e $LOG ] || { echo "$LOG exists"; exit 1; }
CUDA_VISIBLE_DEVICES=$GPU nohup bash -c 'source '"$ENVF"'; export TRITON_CACHE_DIR='$X'/triton_'$RID'; cd '$X'; s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; echo "{\"run_id\": \"'"$RID"'\", \"event\": \"started\", \"t\": $s, \"gpu\": '"$GPU"', \"gpu_type\": \"RTX PRO 6000\"}" >> '"$J"'; '"$CMD"'; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"'"$RID"'\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"where\": \"gs15 gpu '"$GPU"'\"}" >> '"$J"'; exit $rc' > $LOG 2>&1 < /dev/null &
echo "$RID $!"
