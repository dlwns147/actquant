#!/bin/bash
# E-0056 full-run body for ONE budget (one GPU, started by code/launch.sh): for each of the budget's 5 allocations
# (5.155 -> 0-4, 5.762 -> 5-9): gen.py (100 fresh prompts, seed 56056; resumable) then arms.py (every eligible event,
# all 7 arms in one process). Stops at the first failed step with its exit code. Per-step logs in results/logs/.
set -u -o pipefail
B=$1
E=/SSD/actquant_rloop/work/rloop/experiments/E-0056
R=$E/results
L=$R/logs
mkdir -p $R/raw/gen $R/raw/arms $L
export PYTHONDONTWRITEBYTECODE=1
case $B in 5.155) AL="0 1 2 3 4";; 5.762) AL="5 6 7 8 9";; *) echo "bad budget $B"; exit 2;; esac
echo "[full] budget $B allocs $AL gpu $CUDA_VISIBLE_DEVICES code $(cd $E && find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum | cut -d' ' -f1)"
for a in $AL; do
  python3 -u $E/code/gen.py --alloc $a --out $R/raw/gen --heads $R/heads/heads.json > $L/E-0056-full-gen-a$a.log 2>&1 || { echo "[full] gen a$a failed"; exit 11; }
  echo "[full] gen a$a done $(date +%s)"
  python3 -u $E/code/arms.py --alloc $a --gen $R/raw/gen --heads $R/heads/heads.json --out $R/raw/arms > $L/E-0056-full-arms-a$a.log 2>&1 || { echo "[full] arms a$a failed"; exit 12; }
  echo "[full] arms a$a done $(date +%s)"
done
echo "[full] budget $B complete"
