#!/bin/bash
# job126.sh <run_id> <gpu> "<cmd>" (inside gs15 aqrl_main): one detached job; refuses a GPU with a compute process or >= 1 GiB used.
# env = E-0098 env_x19.sh (e98u_code = cluster E-0098/code, checked equal 12-14) + E-0126 code first; $E126C, $A126 as in slurm126.sbatch.
set -u
G=/SSD/actquant_rloop/E-0130; J=$G/jobs.jsonl; RID=$1; GPU=$2; CMD=$3; mkdir -p $G/logs
nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)" && { echo "GPU $GPU has a process"; exit 1; }
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU)" -lt 1024 ] || { echo "GPU $GPU in use"; exit 1; }
LOG=$G/logs/$RID.log; [ ! -e $LOG ] || { echo "$LOG exists"; exit 1; }
CUDA_VISIBLE_DEVICES=$GPU nohup bash -c 'source /SSD/actquant_rloop/work/e98u_code/code/env_x19.sh; export E126C=/SSD/actquant_rloop/E-0126/code A126=/SSD/actquant_rloop/E-0126 E126_PLANDIR=/SSD/actquant_rloop/E-0126/plans TRITON_CACHE_DIR='$G'/triton; export PYTHONPATH=/SSD/actquant_rloop/E-0130/code:$E126C:$PYTHONPATH; cd $TF5; s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; echo "{\"run_id\": \"'"$RID"'\", \"event\": \"started\", \"t\": $s, \"gpu\": '"$GPU"', \"gpu_type\": \"RTX PRO 6000\"}" >> '"$J"'; '"$CMD"'; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"'"$RID"'\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"where\": \"gs15 gpu '"$GPU"'\"}" >> '"$J"'; exit $rc' > $LOG 2>&1 < /dev/null &
echo "$RID $!"
