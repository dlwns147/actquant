#!/bin/bash
# E-0035 finalize: raw cal / dense rows -> results/per_unit.jsonl, metrics.json, outputs.jsonl; then finalize.done.
set -euo pipefail
ED="$(cd "$(dirname "$0")/.." && pwd)"
rm -f "$ED/results/finalize.done"
python3 -B "$ED/code/finalize.py"
cat > "$ED/results/finalize.done" <<EOF
finalized $(date -Iseconds)
runs used:
E-0035-20261204-140559_726047_t19_cal_0_1
E-0035-20261204-140559_a5d116_t19_cal_2_3
E-0035-20261204-140559_2e3ea2_t19_cal_4_5
E-0035-20261204-140559_8de4a8_t19_cal_6_7
E-0035-20261204-164629_78bf79_t19_dense_0_1
E-0035-20261204-164629_e4b103_t19_dense_2_3
E-0035-20261204-164629_d566f3_t19_dense_4_5
E-0035-20261204-164629_054419_t19_dense_6_7
lock: results/raw/lock.json (lock_sha256 fed34aa8e5fe4292c377c47db513bf06bffd9c985dd6ba7b20ca9e70b0612787)
EOF
