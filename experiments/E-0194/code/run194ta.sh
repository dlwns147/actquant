#!/bin/bash
# run194ta.sh NAME ARGS of tap194a.py (env LAWS); log E-0191/logs/tap_NAME.log
set -u; A=/SSD/actquant_rloop; L=$A/E-0191/logs/tap_$1.log; N=$1; shift; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u $A/work/rloop/experiments/E-0194/code/tap194a.py $A/E-0194/$N.npz "$@" > $L 2>&1; r=$?; grep -v Warning $L | tail -n 12 | cut -c1-300; exit $r
