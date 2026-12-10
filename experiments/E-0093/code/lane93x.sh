#!/bin/bash
# E-0093 step 6 lane (one GPU, run by code/job.sh, cwd = tf5 tree). Waits for an EMPTY GPU: no compute process and < 1 GiB used at
# two checks 300 s apart, not the GPU of E-0093-lane, and none of 0 / 3 / 7 before E-0093-lane has taken its GPU (that lane has
# priority on them). Then: 1. unit93x on GPU (U2 / U3)  2. accept93x mixA and mixB (B 1/8/24/128)  3. bench93x
# 4. accept93d fp16 (engine93x fp + engine85 fp in one process, the leg the harness bug blocked). Exit 0 only if all passed.
E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; J=$E93/jobs.jsonl; O=$E93/results/s6
busy() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1)" && return 0
         [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1)" -ge 1024 ]; }
G=
while [ -z "$G" ]; do
  L=$(grep '"run_id": "E-0093-lane", "event": "gpu"' $J | tail -1 | sed 's/.*"gpu_ids": "\([0-9]\)".*/\1/')
  for g in 1 2 4 5 6 0 3 7; do
    [ "$g" = "$L" ] && continue
    [ -z "$L" ] && case $g in 0|3|7) continue;; esac
    busy $g && continue
    sleep 300; busy $g && continue
    [ "$g" = "$(grep '"run_id": "E-0093-lane", "event": "gpu"' $J | tail -1 | sed 's/.*"gpu_ids": "\([0-9]\)".*/\1/')" ] && continue
    G=$g; break
  done
  [ -n "$G" ] || sleep 300
done
export CUDA_VISIBLE_DEVICES=$G; mkdir -p $O
echo "lane93x: GPU $G free at $(date -Is)"
echo "{\"run_id\": \"E-0093-s6lane\", \"event\": \"gpu\", \"gpu_ids\": \"$G\", \"where\": \"local:gpu$G\", \"t\": $(date +%s)}" >> $J
rc=0
timeout 900 python -u $E93/code/unit93x.py --device cuda --out $O/unit93x_cuda.json || { echo "lane93x: unit93x FAILED"; exit 2; }
for c in mixA mixB; do timeout 5400 python -u $E93/code/accept93x.py --cfg $c --Bs 1,8,24,128 --out $O || rc=1; echo "lane93x: accept $c rc $rc $(date -Is)"; done
timeout 3600 python -u $E93/code/bench93x.py --out $O/bench93x.json || rc=1; echo "lane93x: bench rc $rc $(date -Is)"
timeout 3600 python -u $E93/code/accept93d.py --arm fp16 --engines e93:fp,e85 --Bs 1,8,24 --out $O/fp16d || rc=1
echo "lane93x: done rc $rc $(date -Is)"; exit $rc
