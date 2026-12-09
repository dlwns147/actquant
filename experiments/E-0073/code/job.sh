#!/bin/bash
# usage: job.sh <run_id> <gpu> <log> <cmd...>   (rule 6 wrapper: START/EXIT stamps + end line in jobs.jsonl)
RID=$1; GPU=$2; LOG=$3; shift 3
E=/SSD/actquant_rloop/work/rloop/experiments/E-0073
cd /SSD/actquant_rloop/work/rloop
export CUDA_VISIBLE_DEVICES=$GPU
source $E/code/env.sh
nohup bash -c 's=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; '"$*"'; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"'"$RID"'\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> '"$E"'/jobs.jsonl; exit $rc' > $LOG 2>&1 &
echo $!
