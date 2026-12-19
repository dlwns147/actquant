#!/bin/bash
# E-0166 replay worker. usage: run166.sh <gpu> <layers csv> <outdir> <traces csv> <run_id> [extra args]
GPU=$1; LAY=$2; OUT=$3; TRS=$4; RID=$5; shift 5; R=/SSD/actquant_rloop/E-0166
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd $R || exit 1
export CUDA_VISIBLE_DEVICES=$GPU
s=$(date +%s); echo "START $s $(hostname) GPU=$GPU layers $LAY"
python3 -I -u $R/rep166.py --layers $LAY --traces $TRS --capdir $R/cap --out $OUT --heads $R/heads166.json --wtn $R/cap/WT_norm.pt "$@"; rc=$?
e=$(date +%s); echo "EXIT $rc $e layers $LAY"
echo "{\"run_id\": \"$RID\", \"event\": \"end\", \"rc\": $rc, \"t\": $e, \"gpu\": $GPU, \"layers\": \"$LAY\"}" >> $R/jobs.jsonl
