#!/bin/bash
# par_lane.sh <run_id> <gpu> <cmd...>: detached lane on a fixed GPU, START/EXIT stamps, end line in jobs.jsonl.
X=/SSD/actquant_rloop/work/rloop/experiments/E-0095; J=$X/jobs.jsonl; cd $X || exit 1
RID=$1; G=$2; shift 2; export CUDA_VISIBLE_DEVICES=$G
s=$(date +%s); echo "START $s $(hostname) GPUS=$G"
"$@"; rc=$?
e=$(date +%s); echo "EXIT $rc $e"
echo "{\"run_id\": \"$RID\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> $J
exit $rc
