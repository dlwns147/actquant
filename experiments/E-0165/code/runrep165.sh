#!/bin/bash
# E-0165 replay worker. usage: runrep165.sh <gpu> <layers csv> <outdir> <plan> [extra args]
GPU=$1; LAY=$2; OUT=$3; PLAN=$4; shift 4; R=/SSD/actquant_rloop/E-0165
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd $R || exit 1
export CUDA_VISIBLE_DEVICES=$GPU
s=$(date +%s); echo "START $s $(hostname) GPUS=$GPU layers $LAY"
python3 -I -u $R/code/rep165.py --layers $LAY --traces 0,1,2,3,4,5,6,7,8,9,10,11 --capdir $R/cap --gdir $R/out/g --out $OUT --plan $PLAN --wtn $R/cap/WT_norm.pt "$@"; rc=$?
e=$(date +%s); echo "EXIT $rc $e layers $LAY"
echo "{\"run_id\": \"E-0165-p2-rep-g$GPU\", \"event\": \"end\", \"rc\": $rc, \"t\": $e, \"gpu\": $GPU, \"layers\": \"$LAY\"}" >> $R/jobs.jsonl
