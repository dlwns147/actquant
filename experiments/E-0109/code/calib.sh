#!/bin/bash
# inside aqrl_main on gs15: bash calib.sh <gpu> <budget...>   (sequential)
G=$1; shift; mkdir -p /SSD/actquant_rloop/E-0109
source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh
export PYTHONPATH=/SSD/actquant_rloop/E-0109/code:$PYTHONPATH
for B in "$@"; do echo "== budget $B $(date -Is)"
CUDA_VISIBLE_DEVICES=$G python /SSD/actquant_rloop/E-0109/code/calib_gga_b.py --model $M4B --budget $B --out /SSD/actquant_rloop/E-0109/gga_plan_b$B.pt; echo "rc=$? $(date -Is)"; done
