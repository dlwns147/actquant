#!/bin/bash
# E-0094 exec_4: second scorer worker. usage: lane94g.sh <run_id> <gpu,list>
# Waits (max 12 h) for one GPU of the list to be EMPTY (no compute process, < 1 GiB, no E-0094 lock) at two checks 300 s
# apart, takes its mkdir lock, then joins score94b's layer claims (results/scores/). Exits 0 at once if all 36 layers are done.
RID=$1; GPUS=$(echo $2 | tr , " ")
E94=/SSD/actquant_rloop/work/rloop/experiments/E-0094; E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; R=$E94/results; LK=$R/logs
busy() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1)" && return 0
         [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1)" -ge 1024 ]; }
ndone() { ls $R/scores/L*.done 2>/dev/null | wc -l; }
T0=$(date +%s); G=
while [ -z "$G" ]; do
  [ $(ndone) -ge 36 ] && { echo "lane: all layers done, nothing to do"; exit 0; }
  [ $(( $(date +%s) - T0 )) -gt 43200 ] && { echo "lane: no GPU within 12 h"; exit 5; }
  for g in $GPUS; do
    busy $g && continue; [ -d $LK/gpu$g.lock ] && continue
    sleep 300; busy $g && continue
    mkdir $LK/gpu$g.lock 2>/dev/null || continue
    G=$g; break
  done
  [ -n "$G" ] || sleep 300
done
trap "rmdir $LK/gpu$G.lock" EXIT
export CUDA_VISIBLE_DEVICES=$G; echo "lane $RID: GPU $G at $(date -Is)"
source $E93/code/env.sh; export PYTHONPATH=$E94/code:$PYTHONPATH; cd $TF5
timeout 72000 python -u $E94/code/score94b.py --traces $R/calib/traces.jsonl --layers 0:36 --out $R/scores
