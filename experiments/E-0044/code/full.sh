#!/bin/bash
# E-0044 rev 6 full run body (one job, run id E-0044-full, started by code/launch.sh inside the gs15 container).
# Lanes = the GPUs in CUDA_VISIBLE_DEVICES (<= 3); allocation a runs on lane a mod n_lanes.
# 1 gen: 10 allocations x 100 prompts (gen.py resumes a partial gen_<a>.jsonl); 2 select: counts + freshness + panel
# (<= 300 events, seed 44045); 3 panel: all restore arms of an event in one process per allocation; 4 finalize.sh.
# Stops at the first failed step (exit code of that step). Per-step logs: results/logs/E-0044-full-<step>.log
set -u -o pipefail
E=/SSD/actquant_rloop/work/rloop/experiments/E-0044
R=$E/results
L=$R/logs
mkdir -p $R/raw/gen $R/raw/panel $L
export PYTHONDONTWRITEBYTECODE=1
IFS=, read -ra G <<< "$CUDA_VISIBLE_DEVICES"
N=${#G[@]}
lanes() {   # lanes <step>  : runs step_<step> <alloc> per lane in parallel, returns 1 if any failed
  local i pids=() rc=0
  for ((i = 0; i < N; i++)); do
    ( for ((a = i; a < 10; a += N)); do
        CUDA_VISIBLE_DEVICES=${G[$i]} step_$1 $a > $L/E-0044-full-$1-a$a.log 2>&1 || { echo "[full] $1 a$a failed rc $?"; exit 1; }
        echo "[full] $1 a$a done $(date +%s) gpu ${G[$i]}"
      done ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  return $rc
}
step_gen() { python3 -u $E/code/gen.py --alloc $1 --out $R/raw/gen; }
step_panel() { python3 -u $E/code/panel.py --alloc $1 --gen $R/raw/gen --panel $R/raw/panel/panel.json --heads $R/heads/heads.json --out $R/raw/panel; }
echo "[full] lanes ${G[*]} code $(cd $E && find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum | cut -d' ' -f1)"
lanes gen || exit 11
python3 -u $E/code/select_panel.py --gen $R/raw/gen --out $R/raw/panel --allocs 0-9 > $L/E-0044-full-select.log 2>&1 || exit 12
tail -1 $L/E-0044-full-select.log
lanes panel || exit 13
E=$E bash $E/code/finalize.sh > $L/E-0044-full-finalize.log 2>&1 || exit 14
tail -1 $L/E-0044-full-finalize.log
