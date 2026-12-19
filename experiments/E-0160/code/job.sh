#!/bin/bash
# E-0160 detached job wrapper: job.sh <run_id> <gpu> <eta_s> <logname> <cmd...>; stamps START/EXIT in the log, submitted/eta/end lines in /SSD/actquant_rloop/E-0160/jobs.jsonl
X=/SSD/actquant_rloop/E-0160; RID=$1; G=$2; ETA=$3; LOG=$4; shift 4; cd $X || exit 1; mkdir -p logs
u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
if [ "$u" -ge 100 ]; then echo "GPU $G busy ($u MiB), not started"; exit 3; fi
s=$(date +%s)
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"t\": $s, \"gpu\": $G}" >> jobs.jsonl
echo "{\"run_id\": \"$RID\", \"event\": \"eta\", \"t\": $s, \"eta_s\": $ETA}" >> jobs.jsonl
( echo "START $(date -Is)"; CUDA_VISIBLE_DEVICES=$G "$@"; rc=$?; echo "EXIT $rc $(date -Is)"; echo "{\"run_id\": \"$RID\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $X/jobs.jsonl ) > logs/$LOG 2>&1
