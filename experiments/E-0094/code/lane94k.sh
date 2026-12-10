#!/bin/bash
# exec_5: arm 3 grid J pairs on one GPU: lane94k.sh <gpu>
G=$1; E94=/SSD/actquant_rloop/work/rloop/experiments/E-0094; E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; R=$E94/results
mkdir $R/logs/gpu$G.lock 2>/dev/null || { echo "GPU $G locked"; exit 4; }
trap "rmdir $R/logs/gpu$G.lock" EXIT
export CUDA_VISIBLE_DEVICES=$G; source $E93/code/env.sh; export PYTHONPATH=$E94/code:$PYTHONPATH; cd $TF5
timeout 3000 python -u $E94/code/j94.py --mode arch --archs $R/picks/grid_pairs.json --out $R/picks/grid_J.json
