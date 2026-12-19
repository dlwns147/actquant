#!/bin/bash
# usage: drift_worker.sh <gpu> <layers csv> <traces csv> <lens csv> <capdir> <outdir> <runid>
GPU=$1; LAY=$2; TRS=$3; LENS=$4; CAP=$5; OUT=$6; RID=$7; B=/SSD/actquant_rloop/E-0168
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd $B/p3 || exit 1; export CUDA_VISIBLE_DEVICES=$GPU
s=$(date +%s); echo "START $s $(hostname) GPUS=$GPU layers $LAY"
for L in ${LAY//,/ }; do python3 -I -u $B/code/drift168.py --layers $L --traces $TRS --lens $LENS --capdir $CAP --out $OUT || { rc=1; break; }; done; rc=${rc:-0}
e=$(date +%s); echo "EXIT $rc $e"
echo "{\"run_id\": \"$RID\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> $B/p3/jobs_remote.jsonl
exit $rc
