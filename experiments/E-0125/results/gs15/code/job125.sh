#!/bin/bash
# E-0125 single job inside gs15 aqrl_main: job125.sh <run_id> <gpu> <command string>; cwd /SSD/actquant_rloop/E-0125; log logs/<run_id>.log;
# started / end lines -> /SSD/actquant_rloop/E-0125/jobs.jsonl (pulled into experiments/E-0125/results/gs15/).
RID=$1; G=$2; shift 2; source /SSD/actquant_rloop/E-0125/code/env125.sh; cd /SSD/actquant_rloop/E-0125 || exit 1; mkdir -p logs
export CUDA_VISIBLE_DEVICES=$G
J=/SSD/actquant_rloop/E-0125/jobs.jsonl; s=$(date +%s)
echo "{\"run_id\": \"$RID\", \"exp\": \"E-0125\", \"event\": \"started\", \"t\": $s, \"gpu\": $G, \"gpu_type\": \"RTX PRO 6000\"}" >> $J
bash -c "$*" > logs/$RID.log 2>&1; rc=$?
echo "{\"run_id\": \"$RID\", \"exp\": \"E-0125\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"t\": $(date +%s), \"gpu\": $G, \"gpu_type\": \"RTX PRO 6000\", \"rc\": $rc, \"start\": $s, \"end\": $(date +%s)}" >> $J
