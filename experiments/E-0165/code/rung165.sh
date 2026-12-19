#!/bin/bash
# E-0165 HF worker for grad154 (copy). usage: rung165.sh <gpu> <tracelist e.g. "0 8"> ; one trace after another on the same GPU
GPU=$1; LIST="$2"; R=/SSD/actquant_rloop/E-0165
source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh; cd $R || exit 1
export CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $R/out/g
for k in $LIST; do
  s=$(date +%s); echo "START $s $(hostname) GPUS=$GPU trace $k"
  python3 -u code/grad154.py --stream $R/streams/stream$k.pt --T 16384 --out $R/out/g --tag s$k --skip-full; rc=$?
  e=$(date +%s); echo "EXIT $rc $e trace $k"
  echo "{\"run_id\": \"E-0165-p2-grad-s$k\", \"event\": \"end\", \"rc\": $rc, \"t\": $e, \"gpu\": $GPU}" >> $R/jobs.jsonl
done
