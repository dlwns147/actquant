#!/bin/bash
# E-0124 p1 single job (gs15, inside aqrl_main): job124.sh <run_id> <gpu> <command string>. started / end lines -> gs15 jobs_gs15.jsonl, log logs/<run_id>.log. cwd /SSD/actquant_rloop/E-0124.
RID=$1; G=$2; shift 2; source /SSD/actquant_rloop/E-0124/code/env124g.sh; cd /SSD/actquant_rloop/E-0124 || exit 1; mkdir -p logs cells acc
J=/SSD/actquant_rloop/E-0124/jobs_gs15.jsonl; s=$(date +%s)
echo "{\"run_id\": \"$RID\", \"exp\": \"E-0124\", \"event\": \"started\", \"t\": $s, \"gpu\": $G, \"gpu_type\": \"RTX PRO 6000\"}" >> $J
export TRITON_CACHE_DIR=/tmp/triton124_$G
bash -c "$*" > logs/$RID.log 2>&1; rc=$?
echo "{\"run_id\": \"$RID\", \"exp\": \"E-0124\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"gpu_type\": \"RTX PRO 6000\", \"rc\": $rc, \"start\": $s, \"end\": $(date +%s)}" >> $J
