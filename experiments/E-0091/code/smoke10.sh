#!/bin/bash
# E-0091 hybrid FP arm smoke: 4 smoke items (2 A, 2 B), cap 64, B=1 vs B=4 (engine hyb93b BF16). GPU $1. raw -> raw10_smoke
cd /SSD/actquant_rloop/work/rloop/experiments/E-0091 || exit 1
O=/SSD/actquant_rloop/E-0091/raw10_smoke
bash code/job.sh E-0091-r10-smoke-g$1 $1 hybrid6 "rc=0; for b in 1 4; do timeout 1500 python -u \$E91/code/run91hf.py --out /SSD/actquant_rloop/E-0091/raw10_smoke --sel smoke --cap_override 64 --B \$b --tag _B\$b --mem_gib 88 || rc=1; done; (exit \$rc)"
