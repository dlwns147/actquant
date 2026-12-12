#!/bin/bash
# job105.sh <run_id> <gpu> "<cmd>" (gs15, inside container aqrl_main; pushed by x105.sh): GPU must have no process and < 1 GiB used; nohup; prints the pid.
# env: E-0098 env.sh, engine98i code copy e98i_code (as env_x13.sh), E-0105 code + E-0100 arms100.py; end line -> /SSD/actquant_rloop/E-0105/jobs_gs15.jsonl
set -u
G15=/SSD/actquant_rloop/E-0105; RID=$1; G=$2; CMD=$3; LOG=$G15/logs/$RID.log; J=$G15/jobs_gs15.jsonl
nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $G)" && { echo "GPU $G has a process"; exit 1; }
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)" -lt 1024 ] || { echo "GPU $G in use"; exit 1; }
[ ! -e $LOG ] || { echo "$LOG exists"; exit 1; }
CUDA_VISIBLE_DEVICES=$G nohup bash -c 'source /SSD/actquant_rloop/work/e98i_code/code/env_x13.sh; export E105='$G15' E100C='$G15'/e100; export PYTHONPATH='$G15'/code:'$G15'/e100:$PYTHONPATH; cd $TF5; s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; '"$CMD"'; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"'"$RID"'\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> '"$J"'; exit $rc' > $LOG 2>&1 < /dev/null &
echo $!
