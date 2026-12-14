#!/bin/bash
# E-0121 p1d single job (gs15, inside aqrl_main): job1d.sh <run_id> <gpu> <command string>. Writes started / end lines to jobs_gs15.jsonl, log logs/<run_id>.log.
RID=$1; G=$2; shift 2; source /SSD/actquant_rloop/E-0121/code/env121g.sh; cd /SSD/actquant_rloop/E-0121 || exit 1; mkdir -p logs
J=/SSD/actquant_rloop/E-0121/jobs_gs15.jsonl; s=$(date +%s)
echo "{\"run_id\": \"$RID\", \"exp\": \"E-0121\", \"event\": \"started\", \"t\": $s, \"gpu\": $G, \"gpu_type\": \"RTX PRO 6000\"}" >> $J
bash -c "$*" > logs/$RID.log 2>&1; rc=$?
echo "{\"run_id\": \"$RID\", \"exp\": \"E-0121\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"gpu_type\": \"RTX PRO 6000\", \"rc\": $rc, \"start\": $s, \"end\": $(date +%s)}" >> $J
echo "[job1d] $RID rc $rc $(date +%T)"
