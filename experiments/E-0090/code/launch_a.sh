#!/bin/bash
# Phase A (registered, cannot change): arms fp, kv4, kv3, kv2 x 4 shards of 50 items (200 MATH items), cap 32768, one detached job per GPU
# (0, 3, 7) chaining its (arm, shard) units; unit u = 4*shard + arm index, GPU lane = u mod 3 (shard-major, so complete paired shards land
# first). Each unit <= 2 h (timeout); finished units are skipped on a re-run (resumable). Refuses a GPU with >= 1 GB used or a second launch.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0090 || exit 1
grep -q '"run_id": "E-0090-A-g0"' jobs.jsonl 2>/dev/null && { echo "phase A already launched"; exit 1; }
GPUS=(0 3 7); ARMS=(fp kv4 kv3 kv2)
for G in "${GPUS[@]}"; do used=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 1000 ] || { echo "GPU $G in use ($used MiB); nothing started"; exit 1; }; done
for L in 0 1 2; do
  C='rc=0'
  for u in $(seq $L 3 15); do s=$((u / 4)); x=${ARMS[$((u % 4))]}; C="$C; timeout 7200 python -u \$E90/code/hybrid90.py --arm $x --shard $s --bs 50 --out \$RAW || rc=1"; done
  C="$C; flock \$E90/results/.finlock bash \$E90/code/finalize.sh; (exit \$rc)"
  bash code/job.sh E-0090-A-g${GPUS[$L]} ${GPUS[$L]} "$C"
done
