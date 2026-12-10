#!/bin/bash
# E-0094 p1 GPU lane: waits for an EMPTY GPU (no compute process, < 1 GiB, two checks 300 s apart; not a GPU E-0093 lanes have claimed), then runs gpu94.py stages A, B, C, D separately.
E94=/SSD/actquant_rloop/work/rloop/experiments/E-0094; E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; J=$E94/jobs.jsonl; O=$E94/results/probes
busy() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1)" && return 0
         [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1)" -ge 1024 ]; }
claimed() { grep -h '"event": "gpu"' $E93/jobs.jsonl | grep -o '"gpu_ids": "[0-9]"' | grep -q "\"$1\""; }
G=
while [ -z "$G" ]; do
  for g in 7 3 0 6 5 4 2 1; do
    busy $g && continue; claimed $g && continue
    sleep 300; busy $g && continue; claimed $g && continue
    G=$g; break
  done
  [ -n "$G" ] || sleep 300
done
export CUDA_VISIBLE_DEVICES=$G; echo "lane94: GPU $G free at $(date -Is)"
echo "{\"run_id\": \"E-0094-p1gpu\", \"event\": \"gpu\", \"gpu_ids\": \"$G\", \"where\": \"local:gpu$G\", \"t\": $(date +%s)}" >> $J
source $E93/code/env.sh; export PYTHONPATH=$E94/code:$PYTHONPATH; cd $TF5; rc=0
for s in A B C D; do timeout 3000 python -u $E94/code/gpu94.py --stages $s --out $O/gpu94_$s.json || { rc=1; echo "lane94: stage $s FAILED"; }; echo "lane94: stage $s done $(date -Is)"; done
exit $rc
