#!/bin/bash
# exec_6 smoke: 4 items, cap 1200, T24a_knap_long, B 8 then B 1 (tokens must be identical). usage smoke94.sh <gpu>
G=$1; E94=/SSD/actquant_rloop/work/rloop/experiments/E-0094; E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; R=$E94/results
mkdir $R/logs/gpu$G.lock 2>/dev/null || { echo "GPU $G locked"; exit 4; }
trap "rmdir $R/logs/gpu$G.lock" EXIT
export CUDA_VISIBLE_DEVICES=$G; source $E93/code/env.sh; export PYTHONPATH=$E94/code:$PYTHONPATH; cd $TF5
O=$R/smoke/run94; rm -f $O/*.jsonl
python -u $E94/code/run94.py --arm T24a_knap_long --out $O --smoke 4 --B 8 --cap 1200 --tag _B8 || exit $?
python -u $E94/code/run94.py --arm T24a_knap_long --out $O --smoke 4 --B 1 --cap 1200 --tag _B1
