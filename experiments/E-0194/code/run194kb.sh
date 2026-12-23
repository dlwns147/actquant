#!/bin/bash
# run194kb.sh NAME SPEC SET HEADS LO HI [B]: patch194b.py -> E-0194/NAME.npz, log E-0191/logs/patch_NAME.log
set -u; A=/SSD/actquant_rloop; L=$A/E-0191/logs/patch_$1.log; N=$1; shift; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u $A/work/rloop/experiments/E-0194/code/patch194b.py $A/E-0194/$N.npz "$@" > $L 2>&1; r=$?; grep -v Warning $L | tail -n 12 | cut -c1-300; exit $r
