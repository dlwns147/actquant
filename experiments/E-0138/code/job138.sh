#!/bin/bash
# E-0138 job wrapper (gs15 aqrl_main): job138.sh <run_id> <gpu> "<cmd>"; refuses a GPU with a process or >= 1 GiB used; log + START/EXIT stamps in $X/logs/<run_id>.log
set -u
X=/SSD/actquant_rloop/E-0138; RID=$1; G=$2; CMD=$3; mkdir -p $X/logs; cd $X || exit 1
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)" -lt 1024 ] || { echo "GPU $G in use"; exit 1; }
LOG=$X/logs/$RID.log; [ ! -e $LOG ] || { echo "$LOG exists"; exit 1; }
CUDA_VISIBLE_DEVICES=$G nohup bash -c 'source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh; export TRITON_CACHE_DIR=/tmp/triton138_'$G' PYTHONPATH='$X'/code:$PYTHONPATH; cd '$X'; s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; '"$CMD"'; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; exit $rc' > $LOG 2>&1 < /dev/null &
echo "pid $!"
