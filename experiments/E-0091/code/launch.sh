#!/bin/bash
# E-0091 full run: dense arms fp16 w4kv4 w4kv2 knap5.155 grid5.155 (Qwen3-8B) and hybrid arms fp kv4 kv2 (Qwen3.5-4B), every item of
# /SSD/actquant_rloop/E-0091/items/{dense,hybrid}.json (all tasks x lengths), one detached job per GPU chaining its arms (8 arm units
# dealt round-robin over the GPUs given). Resumable (finished ids skipped). Each arm process <= 4 h (timeout): <= 32 GPU-h hard bound,
# ~14 GPU-h expected (exec_1 smoke timings). Refuses: no prereg.lock, a GPU with >= 1 GB used, or a second launch.
#   bash code/launch.sh 0 3 7          (GPU ids; whole GPUs that are EMPTY at launch)
cd /SSD/actquant_rloop/work/rloop/experiments/E-0091 || exit 1
[ -f prereg.lock ] || { echo "no prereg.lock: prereg not locked; nothing started"; exit 1; }
grep -q '"run_id": "E-0091-full-' jobs.jsonl 2>/dev/null && { echo "full run already launched"; exit 1; }
[ $# -ge 1 ] || { echo "usage: launch.sh <gpu> [<gpu> ...]"; exit 1; }
for G in "$@"; do used=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 1000 ] || { echo "GPU $G in use ($used MiB); nothing started"; exit 1; }; done
UNITS=(dense:fp16 hybrid:fp dense:w4kv2 hybrid:kv2 dense:w4kv4 hybrid:kv4 dense:knap5.155 dense:grid5.155)
GP=("$@"); N=${#GP[@]}; R=/SSD/actquant_rloop/E-0091/raw; mkdir -p $R
for ((l = 0; l < N; l++)); do
  C='rc=0'; M=""
  for ((u = l; u < ${#UNITS[@]}; u += N)); do
    m=${UNITS[$u]%%:*}; x=${UNITS[$u]#*:}
    if [ $m = dense ]; then C="$C; (source \$E91/code/env_dense.sh; cd \$TF5; timeout 14400 python -u \$E91/code/run91.py --arm $x --out $R --mem_gib 88) || rc=1"
    else C="$C; (source \$E91/code/env_hybrid.sh; cd \$TF5; timeout 14400 python -u \$E91/code/hybrid91.py --arm $x --out $R --bs 4 --mem_gib 88) || rc=1"; fi
  done
  C="$C; flock \$E91/results/.finlock bash \$E91/code/finalize.sh; (exit \$rc)"
  bash code/job.sh E-0091-full-g${GP[$l]} ${GP[$l]} dense "$C"
done
