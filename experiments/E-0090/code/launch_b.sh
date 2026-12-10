#!/bin/bash
# Phase B (only after experiments/E-0090/prereg.lock exists): the distinct picks in results/picks/picks.json (status "run"; specs
# results/picks/<arm>.json) x 4 shards of 50 items, cap 32768, same runner / items / seeds as phase A. One detached job per phase-A lane
# (GPU 0, 3, 7): it first waits until its phase-A lane wrote its end line in jobs.jsonl (a file check, never a pid), then chains its units
# (unit u = shard-major over arms, lane = u mod 3; <= 2 h each, resumable), then finalize. Refuses without the lock or a second launch.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0090 || exit 1
[ -f prereg.lock ] || { echo "no prereg.lock: phase B not launched"; exit 1; }
grep -q '"run_id": "E-0090-B-g0"' jobs.jsonl 2>/dev/null && { echo "phase B already launched"; exit 1; }
ARMS=($(python3 -c "import json; print(' '.join(k for k, v in json.load(open('results/picks/picks.json'))['arms'].items() if v['status'] == 'run'))"))
for x in "${ARMS[@]}"; do [ -f results/picks/$x.json ] || { echo "no spec $x"; exit 1; }; done
GPUS=(0 3 7); NA=${#ARMS[@]}; NU=$((NA * 4))
for L in 0 1 2; do
  G=${GPUS[$L]}
  C="while ! grep -q '\"run_id\": \"E-0090-A-g$G\", \"event\": \"end\"' \$E90/jobs.jsonl; do sleep 120; done; echo phase-A lane g$G ended \$(date +%s); rc=0"
  for u in $(seq $L 3 $((NU - 1))); do s=$((u / NA)); x=${ARMS[$((u % NA))]}; C="$C; timeout 7200 python -u \$E90/code/hybrid90.py --arm $x --spec \$E90/results/picks/$x.json --shard $s --bs 50 --out \$RAW || rc=1"; done
  C="$C; flock \$E90/results/.finlock bash \$E90/code/finalize.sh; (exit \$rc)"
  bash code/job.sh E-0090-B-g$G $G "$C"
done
