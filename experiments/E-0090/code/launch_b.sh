#!/bin/bash
# Phase B (revision after review 1, cost rule): the 8 distinct picks in results/picks/picks.json (status "run"; specs results/picks/<arm>.json)
# on items 0-149 only = 3 shards of 50 (n = 150: 27 GPU-h / (8 arms x ~1.1 GPU-h per 50 items) = 153, rounded down to the shard size),
# cap 32768, same runner / items / seeds as phase A. One detached job per GPU 1, 2, 4 only (5, 6 go to E-0091; E-0089's GPUs); each waits until E-0089's own job
# on that GPU wrote its end line in E-0089/jobs.jsonl (file check, never a pid) and the GPU shows < 1 GB used (<= 20 min extra, then goes on and
# logs it), then chains its units (unit u = shard-major over arms, lane = u mod 3 -> 8 units per lane, ~8.8 h, 24 units ~26.4 GPU-h <= 27 cap; <= 2 h each, resumable), then finalize. GPUs 0, 3, 7 are phase A's.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0090 || exit 1
[ -f prereg.lock ] || { echo "no prereg.lock: phase B not launched"; exit 1; }
grep -q '"run_id": "E-0090-B2-g' jobs.jsonl 2>/dev/null && { echo "phase B already launched"; exit 1; }
ARMS=($(python3 -c "import json; print(' '.join(k for k, v in json.load(open('results/picks/picks.json'))['arms'].items() if v['status'] == 'run'))"))
for x in "${ARMS[@]}"; do [ -f results/picks/$x.json ] || { echo "no spec $x"; exit 1; }; done
GPUS=(1 2 4); NG=${#GPUS[@]}; NA=${#ARMS[@]}; NS=3; NU=$((NA * NS))
for L in $(seq 0 $((NG - 1))); do
  G=${GPUS[$L]}
  C="while ! grep -q '\"run_id\": \"E-0089-B-g$G\", \"event\": \"end\"' /SSD/actquant_rloop/work/rloop/experiments/E-0089/jobs.jsonl; do sleep 120; done; for w in \$(seq 10); do m=\$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G); [ \"\$m\" -lt 1024 ] && break; sleep 120; done; echo E-0089 lane g$G ended, gpu used \${m} MiB at \$(date +%s); rc=0"
  for u in $(seq $L $NG $((NU - 1))); do s=$((u / NA)); x=${ARMS[$((u % NA))]}; C="$C; timeout 7200 python -u \$E90/code/hybrid90.py --arm $x --spec \$E90/results/picks/$x.json --shard $s --bs 50 --out \$RAW || rc=1"; done
  C="$C; flock \$E90/results/.finlock bash \$E90/code/finalize.sh; (exit \$rc)"
  bash code/job.sh E-0090-B2-g$G $G "$C"
done
