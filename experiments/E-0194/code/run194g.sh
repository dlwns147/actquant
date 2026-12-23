#!/bin/bash
# run194g.sh ARGS of grad194.py (test ... | NAME SPEC SET LO HI [B]); log E-0191/logs/grad_*.log
set -u; A=/SSD/actquant_rloop; L=$A/E-0191/logs/grad_$1_${4:-t}.log; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; if [ $1 = test ]; then set -- "$@"; else N=$1; shift; set -- $A/E-0194/$N.npz "$@"; fi
python -u $A/work/rloop/experiments/E-0194/code/grad194.py "$@" > $L 2>&1; r=$?; grep -v Warning $L | tail -n 25 | cut -c1-300; exit $r
